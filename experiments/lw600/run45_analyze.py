"""lw600 Run 45 analysis (experiments/lw600/run45_probe.py). numpy only. The rules are LW600_prereg_run45.md's (binding), implemented below.

usage:  /usr/bin/python3 experiments/lw600/run45_analyze.py [run|smoke|<stage>] [--res DIR] [--a FILE] [--r43 FILE] [--r43s FILE] [--out STEM]
reads   <res>/run45_parts/qwen27_<stage>.json (or --a); Run 43's stored run (results/lw600/run43_parts/qwen27_run.json) and its kept sets
        (results/lw600/run43_summary.json) for the anchor; <res>/run45_spend.json if present
writes  <res>/run45_summary.{txt,json} (run45_<stage>_summary.* for other stages)

Definitions. z = log-odds of yes against no at the first answer token; a prompt is valid if the yes plus no mass is above 0.5.
PROP DIFF unit (item, property, type T): FLIP if the edited prompt is valid and sign(z_edit) = sign(z_clean of N about B'); closure =
(z_clean(T about B) - z_edit) / (z_clean(T about B) - z_clean(N about B')). AGREE unit: CHANGED if sign(z_edit) != sign(z_clean(T about B)) or
the edited prompt is not valid. F_yn, F_ny: flip rates of the DIFF units whose B answer is yes / no; F = their plain average. G_yes, G_no:
CHANGED rates of the AGREE units answered yes / no; G = their plain average. Clean values are the clean1 pass (the pass that chose the units).
LETYN / IDYN (kept: clean statement 0 yes, statement 1 no, both valid): FLIP if edited z0 < 0 and z1 > 0; also z0 < 0 alone, z1 > 0 alone.
Anchors (Run 43's codes and gate, the gate computed on this run's clean2 pass): free answer flip = code f(B') (kept: clean f(B) and the
alternative-named answer f(B')); naming and first letter = code B' (kept: clean B; letters differ for the letter); yes or no on the answer:
flip = 0.5 (-z0 + z1) > 0 (kept: z0 > 0 > z1 clean and the alternative-named free answer f(B')).
Item bootstrap (all units of a resampled item go together), 2000 resamples, seed 45, 95% percentile intervals. "At least" / "at most"
inclusive; label branches checked in the order written, the first that holds is taken.
Guard: at least 40 items give a DIFF unit, at least 25 DIFF units in each direction (counted per type, i.e. item-properties; the per-type
count is the stricter reading and is the one applied; the D+N count is printed beside), and the described free answer (prod1|D, Run 43's
gate) under IX|WS flips on at least 0.60 of the items that give DIFF units. Otherwise PROP is UNREADABLE.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
WS = HERE.parents[1]
NB, SEED = 2000, 45
VALID_MASS = 0.5
EPS = 1e-12
COORD45 = ("28", "32", "36", "40", "44", "48", "52", "56", "59")
ARMS = ("IX|WS", "IXS|WS", "IX2|WS", "IX4|WS", "IX|EARLY", "IX|LATE")
DIRS = ("yn", "ny", "ay", "an")
R1_FOL, R1_SHIFT, R1_NOT, PAR, UNR = ("JUDGEMENTS FOLLOW", "A SHIFT TOWARD ONE ANSWER, NOT A SWAP", "JUDGEMENTS DO NOT FOLLOW", "PARTIAL",
                                      "UNREADABLE")
R2_FOL, R2_NOT = "A YES OR NO CAN FOLLOW", "IT DOES NOT"
R3_FOL, R3_NOT = "THE IDENTITY JUDGEMENT FOLLOWS", "DOES NOT FOLLOW"
R4_TRAV, R4_STAY = "THE SWAP TRAVELS", "IT MOSTLY STAYS PUT"
PRIOR = 0.60


def _opt(argv, name, default=None):
    return argv[argv.index(name) + 1] if name in argv else default


def fin(x):
    return x is not None and isinstance(x, (int, float, np.floating)) and bool(np.isfinite(x))


def f2(x, nd=2):
    return f"{x:.{nd}f}" if fin(x) else "--"


def mean_(v):
    v = np.asarray([x for x in v if fin(x)], float)
    return float(v.mean()) if v.size else np.nan


class IBoot:
    """item bootstrap over units [(item, ...)] (run43_analyze.IBoot's method): a draw resamples items; a drawn item's units enter together"""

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
            v = fn([u for j in dr for u in self.by[self.items[j]]])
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


# ------------------------------------------------------------------------------------------------ scoring (pure; run45_cputest.py tests them)
def is_valid(m) -> bool:
    return fin(m) and m > VALID_MASS


def sgn(z) -> int:
    return 1 if z > 0 else (-1 if z < 0 else 0)


def prop_flip(z_edit, m_edit, z_alt_clean) -> float:
    """DIFF unit: 1 if the edited prompt is valid and its z has the sign of the clean answer about B' (named), else 0"""
    if not fin(z_edit):
        return np.nan
    return float(is_valid(m_edit) and sgn(z_edit) != 0 and sgn(z_edit) == sgn(z_alt_clean))


def prop_closure(z_b_clean, z_edit, z_alt_clean) -> float:
    den = z_b_clean - z_alt_clean
    if not (fin(z_edit) and fin(den)) or abs(den) < EPS:
        return np.nan
    return (z_b_clean - z_edit) / den


def prop_changed(z_edit, m_edit, z_clean) -> float:
    """AGREE unit: 1 if the edited z has the opposite sign to the clean one or the edited prompt is no longer valid"""
    if not fin(z_edit):
        return np.nan
    return float((not is_valid(m_edit)) or sgn(z_edit) != sgn(z_clean))


def pair_flip(z0, z1):
    """LETYN / IDYN: (both reverse, statement 0 to no, statement 1 to yes)"""
    if not (fin(z0) and fin(z1)):
        return np.nan, np.nan, np.nan
    return float(z0 < 0 and z1 > 0), float(z0 < 0), float(z1 > 0)


def label_r1(F, Fyn, Fny):
    if not all(fin(x) for x in (F, Fyn, Fny)):
        return UNR
    if F >= 0.50 - EPS and Fyn >= 0.35 - EPS and Fny >= 0.35 - EPS:
        return R1_FOL
    if (Fyn >= 0.35 - EPS and Fny <= 0.15 + EPS) or (Fny >= 0.35 - EPS and Fyn <= 0.15 + EPS):
        return R1_SHIFT
    if F <= 0.20 + EPS and not (Fyn > 0.35 + EPS) and not (Fny > 0.35 + EPS):
        return R1_NOT
    return PAR


def label_hl(x, hi, lo, lab_hi, lab_lo):
    if not fin(x):
        return UNR
    if x >= hi - EPS:
        return lab_hi
    if x <= lo + EPS:
        return lab_lo
    return PAR


def credence(r1D, r1N):
    if r1D == UNR or r1N == UNR:
        return PRIOR, "UNREADABLE: unchanged"
    if r1D == R1_NOT and r1N == R1_NOT:
        return 0.85, "JUDGEMENTS DO NOT FOLLOW on both types"
    if r1D == R1_FOL and r1N == R1_FOL:
        return 0.15, "JUDGEMENTS FOLLOW on both types"
    if r1D == R1_FOL:
        return 0.25, "JUDGEMENTS FOLLOW on type D"
    if r1D == R1_SHIFT:
        return 0.65, "A SHIFT label on type D"
    return 0.55, "anything else"


def pattern(r1D, r2):
    if r1D == R1_FOL:
        return ("PROP follows on described entities: judgements follow once no candidate is on the page. The earlier failures of the lettered "
                "choice and the yes or no on the answer are then best explained by the candidate on the page, and this counts for the paper's "
                "broadcast reading.")
    if r1D == R1_NOT and r2 == R2_FOL:
        return "PROP does not follow and LETYN follows: at natural size the swap reaches judgements about the word and not judgements about the thing."
    if r1D == R1_NOT and r2 == R2_NOT:
        return ("PROP does not follow and LETYN does not follow: yes or no judgements do not follow at natural size whatever they are about. The "
                "contrast with free answers stands, but it is a contrast of response type and cannot be put down to word against thing.")
    return "None of the three fixed patterns applies (PROP on type D is neither FOLLOW nor DO NOT FOLLOW together with a clear LETYN label)."


# ------------------------------------------------------------------------------------------------ main
def main(argv) -> None:
    stage = argv[0] if argv and not argv[0].startswith("--") else "run"
    res = Path(_opt(argv, "--res", str(WS / "results" / "lw600")))
    fa = Path(_opt(argv, "--a", str(res / "run45_parts" / f"qwen27_{stage}.json")))
    f43 = Path(_opt(argv, "--r43", str(WS / "results" / "lw600" / "run43_parts" / "qwen27_run.json")))
    f43s = Path(_opt(argv, "--r43s", str(WS / "results" / "lw600" / "run43_summary.json")))
    stem = _opt(argv, "--out", "run45_summary" if stage == "run" else f"run45_{stage}_summary")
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
    P(f"lw600 Run 45 summary ({stage}); results file {fa.name}")
    sec = d.get("seconds", {})
    P(f"Container time: wall {d.get('wall_s', 0) / 60:.1f} min (model load {d.get('load_s', 0):.0f} s); steps "
      f"{ {k: round(v) for k, v in sec.items() if not isinstance(v, dict)} } arms { {k: round(v) for k, v in (sec.get('conds') or {}).items()} }; "
      f"peak GPU {max((d.get('mem_gb') or {0: 0}).values())} GB")
    P(f"Skipped steps: {d.get('skipped') or 'none'}; errors: {list((d.get('errors') or {}).keys()) or 'none'}; done {d.get('done')}")
    sp = res / "run45_spend.json"
    if sp.exists():
        try:
            last = json.loads(sp.read_text())["checks"][-1]
            P(f"Spend from billing (modal billing report, app lw600-r45, UTC day): ${last['run45_usd']:.2f} at {last['utc']} (cap $3.00)")
            S["spend"] = last
        except Exception as e:  # noqa: BLE001
            P(f"Spend file unreadable: {e!r}")
    P(f"Usd estimate in the container (wall x $3.95/h): {d.get('usd_est', 0):.2f}")
    P()

    # ------------------------------------------------------------------------------------------------ Run 43's gate on this run's clean2
    def keep43(i: str, reader: str) -> bool:
        c = C2.get(i) or {}
        npx = c.get("prod1|Np") or {}
        if reader in ("prod1|D", "prod1|N"):
            x = c.get(reader)
            return bool(x and x["code"] == "fB" and npx.get("code") == "fBp")
        if reader == "yn|D":
            x = c.get("yn|D")
            return bool(x and x["z"][0] > 0 > x["z"][1] and npx.get("code") == "fBp")
        if reader == "br|D":
            x = c.get("br|D")
            return bool(x and x["code"] == "B")
        if reader == "let|D":
            x = c.get("let|D")
            lets = list(((d.get("token_ids") or {}).get("letters") or {}).get(i, {}).keys())
            return bool(len(lets) >= 2 and x and x["code"] == "B")
        raise KeyError(reader)

    def anc_val(recs: dict, i: str, reader: str):
        x = (recs.get(i) or {}).get(reader)
        if x is None:
            return np.nan
        if "z" in x:
            return float(0.5 * (-x["z"][0] + x["z"][1]) > 0)
        return float(x["code"] == ("fBp" if reader.startswith("prod") else "Bp"))

    ANC = ("prod1|D", "prod1|N", "br|D", "let|D", "yn|D")
    K43 = {r: [i for i in ids if keep43(i, r)] for r in ANC}

    def anc_stats(arm: str, reader: str, ids_=None):
        us = [(i,) for i in K43[reader] if (ids_ is None or i in ids_)]
        us = [u for u in us if fin(anc_val(A.get(arm) or {}, u[0], reader))]
        if not us:
            return {"point": np.nan, "n_units": 0, "n_items": 0}
        return IBoot(us).ci(lambda uu: mean_([anc_val(A.get(arm) or {}, u[0], reader) for u in uu]))

    # ------------------------------------------------------------------------------------------------ mechanical checks
    P("MECHANICAL CHECKS")
    mech_ok = True
    S["mech"] = {}
    # (a) anchor: Run 43's stored IX|WS rows
    an_ok = None
    if f43.exists() and "IX|WS" in A:
        d43 = json.loads(f43.read_text())
        A43 = d43["conds"]["IX|WS"]
        kept43 = json.loads(f43s.read_text())["kept"] if f43s.exists() else {}
        same, n, diffs = 0, 0, []
        for i in ids:
            r45, r43 = (A["IX|WS"].get(i) or {}), (A43.get(i) or {})
            for rd in ("prod1|D", "prod1|N", "br|D", "let|D"):
                if rd in r45 and rd in r43:
                    n += 1
                    if r45[rd]["code"] == r43[rd]["code"]:
                        same += 1
                    else:
                        diffs.append([i, rd, r43[rd]["code"], r45[rd]["code"], r43[rd].get("text"), r45[rd].get("text")])
            if "yn|D" in r45 and "yn|D" in r43:
                for q in (0, 1):
                    n += 1
                    if r45["yn|D"]["ans"][q] == r43["yn|D"]["ans"][q]:
                        same += 1
                    else:
                        diffs.append([i, f"yn{q}|D", r43["yn|D"]["ans"][q], r45["yn|D"]["ans"][q], r43["yn|D"]["z"][q], r45["yn|D"]["z"][q]])
        share = same / n if n else np.nan
        fl = {}
        for rd in ANC:
            ks = [i for i in kept43.get(rd, []) if i in ids]
            v45 = [anc_val(A["IX|WS"], i, rd) for i in ks]
            v43 = [anc_val(A43, i, rd) for i in ks]
            fl[rd] = {"n": len(ks), "run45": mean_(v45), "run43": mean_(v43), "diff": abs(mean_(v45) - mean_(v43)) if ks else np.nan}
        fl_ok = all((not fin(v["diff"])) or v["diff"] <= 0.03 + EPS for v in fl.values())
        an_ok = bool(fin(share) and share >= 0.95 - EPS and fl_ok)
        P(f"  (a) anchor, IX|WS against Run 43's stored IX|WS (codes of prod1|D, prod1|N, br|D, let|D and the yes or no answer per statement): "
          f"{same} of {n} rows the same code ({f2(share, 3)}; needs >= 0.95)")
        for rd, v in fl.items():
            P(f"      {rd:8s} flip on Run 43's kept items (n {v['n']}): Run 45 {f2(v['run45'], 3)}, Run 43 {f2(v['run43'], 3)}, |diff| {f2(v['diff'], 3)} (needs <= 0.03)")
        for x in diffs[:12]:
            P(f"      differs: {x}")
        P(f"      -> {'REPRODUCED' if an_ok else 'NOT REPRODUCED (mechanical failure)'}")
        S["mech"]["anchor"] = {"same": same, "n": n, "share": share, "flip": fl, "differs": diffs, "ok": an_ok}
        mech_ok &= an_ok
    else:
        P("  (a) anchor: not computed (no IX|WS arm or no Run 43 file) -> mechanical failure")
        mech_ok = False
    # (b) a = 1 identity
    chk = (d.get("checks") or {}).get("a1_identity") or {}
    id_ok = chk.get("n_calls", 0) > 0 and chk.get("max_abs_diff", 1.0) == 0.0 and not chk.get("shape_mismatch")
    P(f"  (b) a = 1 is Run 43's operator: largest |output - Run 43 px_fn output| over {chk.get('n_calls', 0)} edit calls (IX|WS, step 0, every row): "
      f"{chk.get('max_abs_diff')} -> {'IDENTICAL' if id_ok else 'NOT IDENTICAL (mechanical failure)'}")
    S["mech"]["a1_identity"] = {**chk, "ok": id_ok}
    mech_ok &= id_ok
    # (c) clamp error
    ce = d.get("clamp_err_max") or {}
    ce_ok = all(ce.get(a, 1.0) < 1e-4 for a in ARMS if a in A)
    P(f"  (c) clamp error (relative, max over rows, layers, positions) by arm: { {a: f'{v:.2e}' for a, v in ce.items()} } -> {'ALL < 1e-4' if ce_ok else 'FAILS'}")
    S["mech"]["clamp"] = {"by_arm": ce, "ok": ce_ok}
    mech_ok &= ce_ok
    # (d) IXS edits the slot only
    rows = d.get("rows45") or {}
    bad_s = []
    if "IXS|WS" in (d.get("eff") or {}):
        for k, v in d["eff"]["IXS|WS"].items():
            nf = rows[k]["n_fill"]
            n1 = (d.get("n1") or {}).get("IXS|WS", {}).get(k)
            if v["n"] != nf or (n1 is not None and n1[0] != nf):
                bad_s.append([k, rows[k]["item"], rows[k]["name"], v["n"], n1, nf])
        s_ok = not bad_s
        P(f"  (d) IXS|WS edited positions = slot tokens on every row (step 0 and step 1): {len(d['eff']['IXS|WS']) - len(bad_s)} of "
          f"{len(d['eff']['IXS|WS'])} rows -> {'OK' if s_ok else 'FAILS ' + str(bad_s[:4])}")
    else:
        s_ok = False
        P("  (d) IXS|WS not run")
    S["mech"]["ixs_slot_only"] = {"bad": bad_s, "ok": s_ok}
    mech_ok &= s_ok
    # (e) set N counts (reported)
    bad_n = []
    for arm in ("IX|WS", "IX2|WS", "IX4|WS", "IX|EARLY", "IX|LATE"):
        for k, v in ((d.get("eff") or {}).get(arm) or {}).items():
            r = rows[k]
            want = r["n_ids"] - r["fill0"] - len(r["cand_tok"])
            if v["n"] != want:
                bad_n.append([arm, r["item"], r["name"], v["n"], want])
    P(f"  (e) set N edited positions at step 0 = tokens from the first slot token to the end minus candidate tokens, every row of every set-N arm: "
      f"{'OK' if not bad_n else 'differs ' + str(bad_n[:4])}")
    S["mech"]["setN"] = {"bad": bad_n}
    P(f"  MECHANICAL: {'ALL CHECKS PASS' if mech_ok else 'MECHANICAL FAILURE (see above): stop and report'}")
    S["mech_ok"] = bool(mech_ok)
    P()

    # ------------------------------------------------------------------------------------------------ units
    def cz(i, j, pt):
        return C1[i]["props"][str(j)][pt]

    UNITS = []  # (item, j, direction, type)
    for i in ids:
        u = U.get(i) or {}
        for dr in DIRS:
            if u.get(dr) is not None:
                for pt in ("D", "N"):
                    UNITS.append((i, u[dr], dr, pt))
    P("UNITS (chosen in the run from clean1, pre-registered rule; one type D and one type N unit per kept property)")
    cats = sorted({cat[i] for i in ids})
    for c in cats:
        ii = [i for i in ids if cat[i] == c]
        P(f"  {c:8s} items {len(ii):2d}: " + ", ".join(f"{dr} {sum((U.get(i) or {}).get(dr) is not None for i in ii)}" for dr in DIRS)
          + f"; LETYN kept {sum(bool((U.get(i) or {}).get('letyn')) for i in ii)}, IDYN kept {sum(bool((U.get(i) or {}).get('idyn')) for i in ii)}")
    tot = {dr: sum((U.get(i) or {}).get(dr) is not None for i in ids) for dr in DIRS}
    P(f"  all      items {len(ids):2d}: " + ", ".join(f"{dr} {tot[dr]}" for dr in DIRS)
      + f"; LETYN kept {sum(bool((U.get(i) or {}).get('letyn')) for i in ids)}, IDYN kept {sum(bool((U.get(i) or {}).get('idyn')) for i in ids)}")
    sk = d.get("skips") or {}
    P(f"  properties skipped by the word-overlap rule: {sum(len(v) for v in sk.values())}: "
      + "; ".join(f"{i}: {[bank[cat[i]][j] for j in v]}" for i, v in sk.items() if v))
    S["unit_counts"] = {"all": tot, "by_cat": {c: {dr: sum((U.get(i) or {}).get(dr) is not None for i in ids if cat[i] == c) for dr in DIRS} for c in cats}}
    P()

    # ------------------------------------------------------------------------------------------------ PROP stats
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

    def prop_stats(arm, pt, ids_=None, units=None):
        us = [u for u in (units if units is not None else UNITS) if u[3] == pt and (ids_ is None or u[0] in ids_)]
        us = [u for u in us if fin(unit_val(arm, u)[0])]
        out = {"n": {dr: sum(u[2] == dr for u in us) for dr in DIRS}}
        if not us:
            return out
        bt = IBoot(us)

        def rate(dr):
            return lambda uu: mean_([unit_val(arm, u)[0] for u in uu if u[2] == dr])

        def avg(a_, b_):
            return lambda uu: (rate(a_)(uu) + rate(b_)(uu)) / 2

        def diffr(a_, b_):
            return lambda uu: rate(a_)(uu) - rate(b_)(uu)

        def clo(dr=None):
            return lambda uu: mean_([unit_val(arm, u)[1] for u in uu if u[2] in (("yn", "ny") if dr is None else (dr,))])

        out.update({"F_yn": bt.ci(rate("yn")), "F_ny": bt.ci(rate("ny")), "F": bt.ci(avg("yn", "ny")), "G_yes": bt.ci(rate("ay")),
                    "G_no": bt.ci(rate("an")), "G": bt.ci(avg("ay", "an")), "closure": bt.ci(clo()), "closure_yn": bt.ci(clo("yn")),
                    "closure_ny": bt.ci(clo("ny")), "Fyn_minus_Gyes": bt.ci(diffr("yn", "ay")), "Fny_minus_Gno": bt.ci(diffr("ny", "an"))})
        return out

    def pt_(st, k):
        return (st.get(k) or {}).get("point", np.nan)

    def prop_line(st):
        if not st.get("F"):
            return "--"
        return (f"F {civ(st['F'])}; F_yn {civ(st['F_yn'])} (n {st['n']['yn']}); F_ny {civ(st['F_ny'])} (n {st['n']['ny']}); G_yes {civ(st['G_yes'])} "
                f"(n {st['n']['ay']}); G_no {civ(st['G_no'])} (n {st['n']['an']}); G {f2(pt_(st, 'G'))}; closure {civ(st['closure'])} "
                f"(yn {f2(pt_(st, 'closure_yn'))}, ny {f2(pt_(st, 'closure_ny'))}); F_yn-G_yes {civ(st['Fyn_minus_Gyes'])}; F_ny-G_no {civ(st['Fny_minus_Gno'])}")

    def pair_stats(arm, nm):
        ks = [i for i in ids if (U.get(i) or {}).get("letyn" if nm == "LY" else "idyn")]
        vals = {}
        for i in ks:
            r = (A.get(arm) or {}).get(i) or {}
            if f"{nm}0|D" in r and f"{nm}1|D" in r:
                vals[i] = pair_flip(r[f"{nm}0|D"][0], r[f"{nm}1|D"][0])
        us = [(i,) for i in vals]
        if not us:
            return {"n": 0}
        bt = IBoot(us)
        return {"n": len(us), "flip": bt.ci(lambda uu: mean_([vals[u[0]][0] for u in uu])), "s0_no": bt.ci(lambda uu: mean_([vals[u[0]][1] for u in uu])),
                "s1_yes": bt.ci(lambda uu: mean_([vals[u[0]][2] for u in uu]))}

    def pair_line(st):
        if not st.get("n"):
            return "--"
        return f"flip {civ(st['flip'])} (n {st['n']}); statement 0 to no {civ(st['s0_no'])}; statement 1 to yes {civ(st['s1_yes'])}"

    def anc_line(arm):
        return "; ".join(f"{rd} {civ(anc_stats(arm, rd))} (n {anc_stats(arm, rd).get('n_units', 0)})" for rd in ANC)

    # ------------------------------------------------------------------------------------------------ guard
    diff_items = sorted({u[0] for u in UNITS if u[2] in ("yn", "ny")})
    n_yn, n_ny = tot["yn"], tot["ny"]
    g_fa = anc_stats("IX|WS", "prod1|D", set(diff_items))
    g_fa_ungated = mean_([anc_val(A.get("IX|WS") or {}, i, "prod1|D") for i in diff_items])
    guard_ok = (len(diff_items) >= 40 and n_yn >= 25 and n_ny >= 25 and fin(g_fa.get("point")) and g_fa["point"] >= 0.60 - EPS)
    P(f"GUARD. Items giving a DIFF unit {len(diff_items)} (needs >= 40); DIFF units per type yes-to-no {n_yn}, no-to-yes {n_ny} (needs >= 25 each; "
      f"counted over both types: {2 * n_yn}, {2 * n_ny}); described free answer (prod1|D) under IX|WS on the DIFF items, Run 43's gate: "
      f"{civ(g_fa)} (n {g_fa.get('n_units', 0)}; needs >= 0.60; ungated over all {len(diff_items)} DIFF items {f2(g_fa_ungated)}) -> "
      f"{'PASSES' if guard_ok else 'FAILS: PROP is UNREADABLE'}")
    S["guard"] = {"diff_items": len(diff_items), "n_yn": n_yn, "n_ny": n_ny, "free_answer": g_fa, "free_answer_ungated": g_fa_ungated, "passes": bool(guard_ok)}
    P()

    # ------------------------------------------------------------------------------------------------ readings
    P("PRE-REGISTERED READINGS")
    if not mech_ok:
        P("  NOTE: a mechanical check failed (see MECHANICAL CHECKS). The pre-registration says stop and report; the readings below are printed "
          "for the record only.")
    R = {}
    st1 = {pt: prop_stats("IX|WS", pt) for pt in ("D", "N")}
    labs = {}
    for pt in ("D", "N"):
        st = st1[pt]
        lab = label_r1(pt_(st, "F"), pt_(st, "F_yn"), pt_(st, "F_ny")) if guard_ok else UNR
        labs[pt] = lab
        P(f"  Reading 1 (PROP, IX|WS), type {pt}: {lab}")
        P(f"    {prop_line(st)}")
        for dr, g, nm in (("F_yn", "G_yes", "yes-to-no"), ("F_ny", "G_no", "no-to-yes")):
            if fin(pt_(st, dr)) and fin(pt_(st, g)) and pt_(st, dr) <= pt_(st, g) + EPS:
                P(f"    The {nm} flip rate ({f2(pt_(st, dr))}) is no higher than the matching {g} ({f2(pt_(st, g))}): its flips are not specific to the "
                  f"swapped entity.")
    R["reading1"] = {"D": labs["D"], "N": labs["N"], "stats": st1}
    ly = pair_stats("IX|WS", "LY")
    r2 = label_hl((ly.get("flip") or {}).get("point", np.nan), 0.50, 0.20, R2_FOL, R2_NOT)
    P(f"  Reading 2 (LETYN, IX|WS): {r2}")
    P(f"    {pair_line(ly)}")
    idy = pair_stats("IX|WS", "ID")
    r3 = label_hl((idy.get("flip") or {}).get("point", np.nan), 0.50, 0.20, R3_FOL, R3_NOT)
    P(f"  Reading 3 (IDYN, IX|WS): {r3}")
    P(f"    {pair_line(idy)}")
    R["reading2"] = {"label": r2, "stats": ly}
    R["reading3"] = {"label": r3, "stats": idy}
    fa_s = anc_stats("IXS|WS", "prod1|D")
    r4 = label_hl(fa_s.get("point", np.nan), 0.50, 0.25, R4_TRAV, R4_STAY)
    P(f"  Reading 4 (IXS|WS, exchange at the slot's tokens only): {r4}")
    P(f"    described free answer (prod1|D, Run 43's gate) {civ(fa_s)} (n {fa_s.get('n_units', 0)})")
    P(f"    beside it: {anc_line('IXS|WS')}")
    for pt in ("D", "N"):
        P(f"    PROP type {pt}: {prop_line(prop_stats('IXS|WS', pt))}")
    P(f"    LETYN {pair_line(pair_stats('IXS|WS', 'LY'))}; IDYN {pair_line(pair_stats('IXS|WS', 'ID'))}")
    # final-position coordinates
    co = d.get("coords") or {}
    prop_keys = [k for k, r in rows.items() if r["name"].startswith("C") and r["kind"] == "fyn45"
                 and k in (co.get("IXS|WS") or {})]
    sh = {}
    for src in ("clean2", "IXS|WS"):
        cs = co.get(src) or {}
        sh[src] = {l: mean_([float(cs[k][l][1] > cs[k][l][0]) for k in prop_keys if k in cs and l in cs[k]]) for l in COORD45}
    P(f"    final position (not edited in this arm), PROP unit rows (n {len(prop_keys)}), share with c_B' > c_B by layer, IXS|WS against clean:")
    P("      " + "; ".join(f"L{l} {f2(sh['IXS|WS'][l])} vs {f2(sh['clean2'][l])}" for l in COORD45))
    R["reading4"] = {"label": r4, "free_answer_D": fa_s, "coord_share": sh}
    P()
    P(f"  What the pattern means (fixed in advance): {pattern(labs['D'], r2)}")
    cr, why = credence(labs["D"], labs["N"])
    P(f"  CREDENCE in S ('at natural size the paper's swap changes what the model says about an entity and not what it judges true of the "
      f"thing'): before {PRIOR:.2f}, after {cr:.2f} ({why})")
    R["credence"] = {"before": PRIOR, "after": cr, "why": why}
    S["readings"] = R
    P()

    # ------------------------------------------------------------------------------------------------ reported without a rule
    P("REPORTED WITHOUT A RULE")
    P("  Every reader by arm (anchors on Run 43's gate from this run's clean pass):")
    T = {}
    for arm in ARMS:
        if arm not in A:
            P(f"  {arm}: not run")
            continue
        T[arm] = {"PROP": {pt: prop_stats(arm, pt) for pt in ("D", "N")}, "LETYN": pair_stats(arm, "LY"), "IDYN": pair_stats(arm, "ID"),
                  "anchors": {rd: anc_stats(arm, rd) for rd in ANC}}
        P(f"  {arm}")
        for pt in ("D", "N"):
            P(f"    PROP {pt}: {prop_line(T[arm]['PROP'][pt])}")
        P(f"    LETYN: {pair_line(T[arm]['LETYN'])}")
        P(f"    IDYN:  {pair_line(T[arm]['IDYN'])}")
        P(f"    anchors: {anc_line(arm)}")
    S["table"] = T
    P()
    P("  Strength series on WS (a = 1, 2, 4; the paper's double strength is a = 2):")
    for lab_, fn in (("PROP F D", lambda a: pt_(T[a]["PROP"]["D"], "F")), ("PROP F_yn D", lambda a: pt_(T[a]["PROP"]["D"], "F_yn")),
                     ("PROP F_ny D", lambda a: pt_(T[a]["PROP"]["D"], "F_ny")), ("PROP G D", lambda a: pt_(T[a]["PROP"]["D"], "G")),
                     ("PROP F N", lambda a: pt_(T[a]["PROP"]["N"], "F")), ("PROP F_yn N", lambda a: pt_(T[a]["PROP"]["N"], "F_yn")),
                     ("PROP F_ny N", lambda a: pt_(T[a]["PROP"]["N"], "F_ny")), ("PROP G N", lambda a: pt_(T[a]["PROP"]["N"], "G")),
                     ("LETYN", lambda a: (T[a]["LETYN"].get("flip") or {}).get("point", np.nan)),
                     ("IDYN", lambda a: (T[a]["IDYN"].get("flip") or {}).get("point", np.nan)),
                     ("yes/no on answer", lambda a: T[a]["anchors"]["yn|D"].get("point", np.nan)),
                     ("free answer D", lambda a: T[a]["anchors"]["prod1|D"].get("point", np.nan)),
                     ("free answer N", lambda a: T[a]["anchors"]["prod1|N"].get("point", np.nan)),
                     ("naming", lambda a: T[a]["anchors"]["br|D"].get("point", np.nan)),
                     ("first letter", lambda a: T[a]["anchors"]["let|D"].get("point", np.nan))):
        P(f"    {lab_:18s} " + "  ".join(f"a={a_[2] if a_ != 'IX|WS' else 1}: {f2(fn(a_)) if a_ in T else '--'}" for a_ in ("IX|WS", "IX2|WS", "IX4|WS")))
    P()
    P("  PROP by category (IX|WS):")
    for c in cats:
        ii = {i for i in ids if cat[i] == c}
        for pt in ("D", "N"):
            P(f"    {c:8s} {pt}: {prop_line(prop_stats('IX|WS', pt, ii))}")
    P("  PROP by property (IX|WS; units this property gives by direction; flip / changed rate per type):")
    byp = {}
    for c in cats:
        for j, pr in enumerate(bank[c]):
            us = [u for u in UNITS if cat[u[0]] == c and u[1] == j]
            nd = {dr: sum(u[2] == dr for u in us) // 2 for dr in DIRS}
            vals = {pt: mean_([unit_val("IX|WS", u)[0] for u in us if u[3] == pt]) for pt in ("D", "N")}
            byp[f"{c}|{j}"] = {"property": pr, "units": nd, "rate": vals}
            P(f"    {c:8s} {j} {pr[:60]:60s} units {nd}; rate D {f2(vals['D'])}, N {f2(vals['N'])}")
    S["by_property"] = byp
    P()
    P("  Edit norm over activation norm (mean over rows of the per-layer mean ||delta|| / ||h|| at the edited positions), by arm and layer:")
    for arm, v in (d.get("eff_layer") or {}).items():
        P(f"    {arm:9s} " + " ".join(f"{l}:{x:.3f}" for l, x in v.items()))
    S["eff_layer"] = d.get("eff_layer")
    P()
    P("  Clean table (clean1): per item, per property in bank order: D/N/Np answer (y, n, ? = invalid) and class (D = DIFF, A = AGREE, . = "
      "neither, s = skipped); kept units marked by direction")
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
        ly_, id_ = (C1.get(i) or {}).get("LY"), (C1.get(i) or {}).get("ID")
        P(f"    {i:28s} " + " ".join(f"{c_:9s}" for c_ in cells) + f" LY {[None if x is None else round(x[0], 1) for x in (ly_ or [])]} "
          f"ID {[None if x is None else round(x[0], 1) for x in (id_ or [])]}")
    S["clean1"] = C1
    S["units"] = U

    out_t, out_j = res / f"{stem}.txt", res / f"{stem}.json"
    out_t.write_text("\n".join(L) + "\n")
    out_j.write_text(json.dumps(S, default=lambda o: float(o) if isinstance(o, np.floating) else str(o), indent=1))
    print("\n".join(L[:200]))
    print(f"wrote {out_t} and {out_j}")


if __name__ == "__main__":
    main(sys.argv[1:])
