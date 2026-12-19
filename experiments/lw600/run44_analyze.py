"""lw600 Run 44 analysis (pre-registration LW600_prereg_run44.md). Stdlib + numpy.

usage: python3 experiments/lw600/run44_analyze.py run|smoke [--file F] [--out-prefix P]
  run    reads results/lw600/run44_parts/qwen27_run.json (or the _partial file), Run 20 B (results/lw600/run20_parts/qwen27_run_B.json:
         the J and rs NAME and RECOG records that Run 25 reports, the 77 unnamed items, the 67 hard foils) and Run 25 B (llkl, an extra
         check); writes results/lw600/run44_summary.txt and .json
  smoke  reads results/lw600/run44_parts/qwen27_smoke.json; prints every prompt and answer of the smoke items and the same tables
Scoring (pre-registered): a written answer is right if its first word is the name (Run 20's lenient coder, lesion_anomia.name_correct on
the item's accept list); an item counts if right in both orders (w2, w2h) or in at least three of four rotations (w4); a lettered answer
is right by the step-0 letter log-odds (RECOG: z = LSE(A) - LSE(B) on the name's side in both orders; LETTER4: the name's letter has the
highest LSE of the four letters, in at least three of four rotations); VERIFY is right if yes beats no for the name and no beats yes for
the foil. Intervals: 95% item bootstrap (2000 resamples, seed 0). Anchor rule (fixed before the production call): for J and rs, every
NAME text, NAME correctness, NAME step-0 top token and every RECOG step-0 top token and sign of z equal Run 20 B's records item by item
(REPRODUCED; EXACTLY if also every margin and z within 1e-3); NOT REPRODUCED otherwise, or if any step-0 margin or z differs by more than
0.05 -> mechanical failure.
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
LW = WS / "results" / "lw600"
sys.path.insert(0, str(HERE))
_real = sys.modules.get("modal")
sys.modules["modal"] = None
import lesion_anomia as LA  # noqa: E402

if _real is not None:
    sys.modules["modal"] = _real
else:
    sys.modules.pop("modal", None)

CLEAN, J, RS, Z, LL = "clean", "jin|29-59|k10|chat", "rs|29-59|k10|chat", "jz|28-59|k10|zero", "llkl|29-59|chat"
ARMS = [CLEAN, J, RS, Z, LL]
SHORT = {CLEAN: "clean", J: "J", RS: "rs", Z: "Z", LL: "LL"}
NB = 2000
TAU_DRIFT, TAU_EXACT = 0.05, 1e-3
BANDS_LOG = {"28": [28], "29-39": list(range(29, 40)), "40-49": list(range(40, 50)), "50-59": list(range(50, 60))}
READERS = ["NAME", "RECOG", "WRITE2", "WRITE2h", "WRITE4", "LETTER4", "VERIFY", "VERIFYh"]


def _opt(argv, name, default=None):
    return argv[argv.index(name) + 1] if name in argv else default


# ------------------------------------------------------------------------------------------------ pure scoring (tested by run44_cputest)
def lse(xs):
    m = max(xs)
    return m + math.log(sum(math.exp(x - m) for x in xs))


def w_right(text: str, accept) -> bool:
    return bool(LA.name_correct(text, accept))


def both_orders(rights: dict) -> bool:
    """rights {order: bool}: right in both orders (missing counts as wrong)"""
    return bool(rights.get(0)) and bool(rights.get(1))


def three_of_four(rights: dict) -> bool:
    return sum(bool(rights.get(r)) for r in range(4)) >= 3


def recog_right(z: float, order: int) -> bool:
    """order 0: A is the name; order 1: B is the name"""
    return z > 0 if order == 0 else z < 0


def l4_right(l: list, name_at: int) -> bool:
    return all(l[name_at] > l[j] for j in range(4) if j != name_at)


def l4_margin(l: list, name_at: int) -> float:
    return l[name_at] - lse([l[j] for j in range(4) if j != name_at])


def verify_right(y_name: float, y_foil: float) -> bool:
    return y_name > 0 and y_foil < 0


def one_word(text: str) -> bool:
    t = (text or "").strip()
    core = re.sub(r"[.!,;:]+$", "", t)
    return bool(t) and "\n" not in t and bool(re.fullmatch(r"[^\W\d_]+(?:['’\-][^\W\d_]+)*", core))


def wrong_kind(text: str, name_acc, foil: str, hard, opts: list) -> str:
    """what a wrong written answer is: the foil, the hard foil, another listed option, an unlisted word, or empty"""
    w = LA.first_word(text)
    if not w:
        return "empty"
    if LA.word_in(w, name_acc):
        return "name"
    if LA.word_in(w, {foil.lower(), foil.lower() + "s"}):
        return "foil"
    if hard and LA.word_in(w, {hard.lower(), hard.lower() + "s"}):
        return "hard foil"
    if any(LA.word_in(w, {o.lower(), o.lower() + "s"}) for o in opts):
        return "other listed option"
    return "unlisted word"


def sdt(h: int, nh: int, f: int, nf: int):
    """d' and criterion c from hit and false-alarm counts, log-linear correction ((x + 0.5) / (n + 1))"""
    from statistics import NormalDist

    z = NormalDist().inv_cdf
    H, F = (h + 0.5) / (nh + 1), (f + 0.5) / (nf + 1)
    return z(H) - z(F), -(z(H) + z(F)) / 2


def boot(fn, n, seed=0, nb=NB):
    pt = fn(np.arange(n))
    if n < 2:
        return {"point": pt, "lo": None, "hi": None, "n": n}
    rng = np.random.default_rng(seed)
    d = np.array([fn(rng.integers(0, n, n)) for _ in range(nb)], dtype=float)
    d = d[np.isfinite(d)]
    lo, hi = (np.quantile(d, [0.025, 0.975]) if d.size else (np.nan, np.nan))
    return {"point": float(pt), "lo": float(lo), "hi": float(hi), "n": n}


def label1(w2, w2h):
    if w2 is None:
        return "NOT RUN"
    if w2 >= 0.85 and w2h is not None and w2h >= 0.80:
        return "THE NAME CAN BE WRITTEN WHEN IT IS ON THE PAGE"
    if w2 <= 0.60:
        return "THE NAME CANNOT BE WRITTEN"
    return "PARTIAL"


def label1_lowered(w4, w2h):
    """WRITE4 against Reading 1's thresholds lowered by 0.05 (reported without a rule)"""
    if w4 is None:
        return "NOT RUN"
    if w4 >= 0.80 and w2h is not None and w2h >= 0.75:
        return "CAN BE WRITTEN (lowered)"
    if w4 <= 0.55:
        return "CANNOT BE WRITTEN (lowered)"
    return "PARTIAL (lowered)"


def label2(l4):
    if l4 is None:
        return "NOT RUN"
    if l4 >= 0.90:
        return "THE CHOICE SURVIVES FOUR OPTIONS"
    if l4 <= 0.70:
        return "THE CHOICE WAS EASY"
    return "PARTIAL"


def label3(v):
    if v is None:
        return "NOT RUN"
    if v >= 0.80:
        return "VERIFICATION SURVIVES"
    if v <= 0.60:
        return "VERIFICATION FALLS"
    return "PARTIAL"


def credence(l1: str, l2: str):
    """K's credence by the pre-registered rule (first matching line in the rule's order); note when two lines match"""
    hits = []
    if l1.startswith("THE NAME CAN BE WRITTEN") and l2 == "THE CHOICE SURVIVES FOUR OPTIONS":
        hits.append((0.90, "CAN BE WRITTEN and SURVIVES FOUR OPTIONS"))
    if l1 == "THE NAME CANNOT BE WRITTEN":
        hits.append((0.50, "CANNOT BE WRITTEN"))
    if l2 == "THE CHOICE WAS EASY":
        hits.append((0.55, "THE CHOICE WAS EASY"))
    if not hits:
        return 0.75, "any other combination (unchanged)", None
    note = None if len(hits) == 1 else "two lines of the rule match (" + "; ".join(h[1] for h in hits) + "); the first in the rule's order is used"
    return hits[0][0], hits[0][1], note


# ------------------------------------------------------------------------------------------------ item-level records
def item_tables(d, items, keep, hd):
    """{arm: {reader: {item: right bool}}, margins {arm: {reader: {item: float}}}, prompt-level extras}"""
    A = d["anomia"]
    right, marg, fmt, wrong, logs, ver = {}, {}, {}, {}, {}, {}
    for arm in ARMS:
        R, M, F, W, Lg, V = {}, {}, {}, {}, {}, {}
        if arm in A.get("a_name", {}).get("conds", {}):
            c = A["a_name"]["conds"][arm]
            R["NAME"] = {r["item"]: bool(c[str(j)]["correct"]) for j, r in enumerate(A["a_name"]["rows"]) if str(j) in c and "correct" in c[str(j)]}
            F["NAME"] = [one_word(c[k].get("text", "")) for k in c]
        if arm in A.get("a_recog", {}).get("conds", {}):
            c = A["a_recog"]["conds"][arm]
            t, s = {}, {}
            for j, r in enumerate(A["a_recog"]["rows"]):
                o = c.get(str(j))
                if o is None:
                    continue
                t.setdefault(r["item"], {})[r["order"]] = recog_right(o["z"], r["order"])
                s.setdefault(r["item"], []).append(o["z"] if r["order"] == 0 else -o["z"])
            R["RECOG"] = {i: both_orders(v) for i, v in t.items()}
            M["RECOG"] = {i: float(np.mean(v)) for i, v in s.items() if len(v) == 2}
            F["RECOG"] = [c[k]["mass"] > 0.5 for k in c]
        for sn, rd in (("w2", "WRITE2"), ("w2h", "WRITE2h"), ("w4", "WRITE4")):
            if arm not in A.get(sn, {}).get("conds", {}):
                continue
            c = A[sn]["conds"][arm]
            t = {}
            for j, r in enumerate(A[sn]["rows"]):
                o = c.get(str(j))
                if o is None:
                    continue
                it = items[r["item"]]
                ok = w_right(o.get("text", ""), it["accept"])
                t.setdefault(r["item"], {})[r.get("order", r.get("rot"))] = ok
                if not ok:
                    W.setdefault(rd, []).append({"item": r["item"], "kind": wrong_kind(o.get("text", ""), it["accept"], it["foil_name"], hd.get(r["item"]), r["opts"]),
                                                 "text": o.get("text", ""), "opts": r["opts"]})
                if "nt10" in o:
                    Lg.setdefault(rd, []).append({"item": r["item"], "nt10": o["nt10"], "ft10": o["ft10"], "al": o.get("al", {}), "nreset": o.get("nreset", {})})
            R[rd] = {i: (three_of_four(v) if sn == "w4" else both_orders(v)) for i, v in t.items()}
            F[rd] = [one_word(c[k].get("text", "")) for k in c]
        if arm in A.get("l4", {}).get("conds", {}):
            c = A["l4"]["conds"][arm]
            t, s = {}, {}
            for j, r in enumerate(A["l4"]["rows"]):
                o = c.get(str(j))
                if o is None:
                    continue
                t.setdefault(r["item"], {})[r["rot"]] = l4_right(o["l"], r["name_at"])
                s.setdefault(r["item"], []).append(l4_margin(o["l"], r["name_at"]))
            R["LETTER4"] = {i: three_of_four(v) for i, v in t.items()}
            M["LETTER4"] = {i: float(np.mean(v)) for i, v in s.items() if len(v) == 4}
            F["LETTER4"] = [c[k]["mass"] > 0.5 for k in c]
        if arm in A.get("ver", {}).get("conds", {}):
            c = A["ver"]["conds"][arm]
            y = {}
            for j, r in enumerate(A["ver"]["rows"]):
                o = c.get(str(j))
                if o is not None:
                    y.setdefault(r["item"], {})[r["kind"]] = o["y"]
            R["VERIFY"] = {i: verify_right(v["name"], v["foil"]) for i, v in y.items() if "name" in v and "foil" in v}
            R["VERIFYh"] = {i: verify_right(v["name"], v["hard"]) for i, v in y.items() if "name" in v and "hard" in v}
            V = y
            F["VERIFY"] = [c[k]["mass"] > 0.5 for k in c]
        right[arm], marg[arm], fmt[arm], wrong[arm], logs[arm], ver[arm] = R, M, F, W, Lg, V
    return right, marg, fmt, wrong, logs, ver


def share(rt: dict, ids: list):
    ids = [i for i in ids if i in rt]
    if not ids:
        return None
    x = np.array([float(rt[i]) for i in ids])
    return boot(lambda ix: float(x[ix].mean()), len(x))


def retained(m: dict, m0: dict, ids: list):
    ids = [i for i in ids if i in m and i in m0]
    if not ids:
        return None
    a, b = np.array([m[i] for i in ids]), np.array([m0[i] for i in ids])
    return boot(lambda ix: float(a[ix].mean() / b[ix].mean()) if b[ix].mean() != 0 else float("nan"), len(ids))


def f3(x, nd=3):
    return "--" if x is None or (isinstance(x, float) and not math.isfinite(x)) else f"{x:.{nd}f}"


def ci(r, nd=3):
    if not r:
        return "--"
    if r.get("lo") is None:
        return f"{f3(r['point'], nd)} (n {r.get('n')})"
    return f"{f3(r['point'], nd)} [{f3(r['lo'], nd)}, {f3(r['hi'], nd)}] (n {r['n']})"


# ------------------------------------------------------------------------------------------------ anchors
def anchors(d, b20):
    res, worst_all, bad = {}, 0.0, []
    for arm in (J, RS):
        o = {"present": True}
        for sn in ("a_name", "a_recog"):
            c4 = d["anomia"].get(sn, {}).get("conds", {}).get(arm)
            c0 = b20["anomia"][sn]["conds"].get(arm)
            if not c4 or not c0:
                o["present"] = False
                bad.append(f"{SHORT[arm]} {sn} missing")
                continue
            same_rows = d["anomia"][sn]["rows"] == b20["anomia"][sn]["rows"]
            keys = sorted(set(c0) & set(c4), key=int)
            diff_text, diff_top, diff_sign, worst = [], [], [], 0.0
            for k in keys:
                x, y = c4[k], c0[k]
                if sn == "a_name":
                    if x.get("text") != y.get("text") or x.get("correct") != y.get("correct"):
                        diff_text.append([k, y.get("text"), x.get("text")])
                    worst = max(worst, abs(x["margin"] - y["margin"]))
                else:
                    if (x["z"] > 0) != (y["z"] > 0):
                        diff_sign.append(k)
                    worst = max(worst, abs(x["z"] - y["z"]))
                if x.get("top") != y.get("top"):
                    diff_top.append(k)
            o[sn] = {"rows_identical": same_rows, "n": len(keys), "n_ref": len(c0), "text_or_correct_differs": diff_text, "top_differs": diff_top,
                     "sign_differs": diff_sign, "max_abs_readout_diff": worst}
            worst_all = max(worst_all, worst)
            if not same_rows or len(keys) != len(c0) or diff_text or diff_top or diff_sign or worst > TAU_DRIFT:
                bad.append(f"{SHORT[arm]} {sn}")
        res[arm] = o
    verdict = "NOT REPRODUCED" if bad else ("REPRODUCED EXACTLY" if worst_all <= TAU_EXACT else f"REPRODUCED (texts, tops and signs identical; max readout drift {worst_all:.2e})")
    return {"arms": res, "verdict": verdict, "failures": bad, "max_abs_readout_diff": worst_all}


def llkl_check(d, b25):
    out = {}
    if not b25:
        return None
    for sn in ("a_name", "a_recog"):
        c4 = d["anomia"].get(sn, {}).get("conds", {}).get(LL)
        c0 = b25["anomia"].get(sn, {}).get("conds", {}).get(LL)
        if not c4 or not c0:
            out[sn] = None
            continue
        ks = sorted(set(c0) & set(c4), key=int)
        out[sn] = {"n": len(ks), "texts_differ": sum(1 for k in ks if c4[k].get("text") != c0[k].get("text")),
                   "tops_differ": sum(1 for k in ks if c4[k].get("top") != c0[k].get("top")),
                   "max_abs": max([abs(c4[k].get("margin", c4[k].get("z", 0)) - c0[k].get("margin", c0[k].get("z", 0))) for k in ks] or [0])}
    return out


# ------------------------------------------------------------------------------------------------ main
def analyse(d, b20, b25, items, stage):
    L, out = [], {"stage": stage}
    a = L.append
    keep = sorted(int(i) for i in b20["items"]["keep_items"])
    hd = {int(i): str(w) for i, w in b20["hard"]}
    jn = b20["anomia"]["a_name"]["conds"][J]
    rows = b20["anomia"]["a_name"]["rows"]
    unnamed = sorted(rows[int(k)]["item"] for k, o in jn.items() if o["correct"] == 0 and rows[int(k)]["item"] in keep)
    unh = [i for i in unnamed if i in hd]
    out.update({"n_keep": len(keep), "n_unnamed": len(unnamed), "n_hard": len(hd), "n_unnamed_hard": len(unh), "unnamed": unnamed})
    sk = d.get("skipped", [])
    errs = d.get("errors") or {}
    a(f"lw600 Run 44 ({stage}). Container time {d.get('wall_s', 0) / 60:.1f} min (model load {d.get('load_s', 0):.0f} s), done {d.get('done')}, "
      f"Modal timeout {d.get('modal_timeout_s', '--')} s; skipped arms/readers {sk or 'none'}; errors {list(errs) or 'none'}")
    sp = LW / "run44_spend.json"
    if sp.exists():
        s_ = json.loads(sp.read_text())["checks"][-1]
        a(f"Spend from billing (modal billing report, the app lw600-r44, checked {s_.get('utc')}): ${s_.get('run44_usd', 0):.2f} (smoke and production)")
    else:
        a("Spend from billing: not yet fetched (results/lw600/run44_spend.json missing)")
    out["spend"] = json.loads(sp.read_text()) if sp.exists() else None
    a(f"Items: {len(keep)} kept, {len(unnamed)} unnamed (Run 20 B J chat NAME failures), {len(hd)} hard foils ({len(unh)} of them on unnamed items)")
    # anchors
    an = anchors(d, b20) if stage == "run" else None
    out["anchors"] = an
    a("")
    a("== Anchors: NAME and RECOG under J and rs against the records Run 25 reports (Run 20 B's per-item records, the same harness and sets)")
    if an:
        for arm, o in an["arms"].items():
            for sn in ("a_name", "a_recog"):
                v = o.get(sn)
                if v:
                    a(f"  {SHORT[arm]:3s} {sn:8s}: rows identical {v['rows_identical']}, {v['n']}/{v['n_ref']} prompts, text/correct differ {len(v['text_or_correct_differs'])}, "
                      f"step-0 top differs {len(v['top_differs'])}, sign of z differs {len(v['sign_differs'])}, max |readout diff| {v['max_abs_readout_diff']:.2e}")
        a(f"  verdict: {an['verdict']}" + (f"; failures {an['failures']}" if an["failures"] else ""))
        ll = llkl_check(d, b25)
        out["llkl_vs_run25"] = ll
        a(f"  extra (no rule): LL k55 against Run 25 B's llkl records: {ll}")
    else:
        a("  smoke: not checked (different items and batches)")
    right, marg, fmt, wrong, logs, ver = item_tables(d, items, keep, hd)
    # table
    a("")
    a("== Readers by arm: share of items right (95% item bootstrap). Unnamed = the 77 items J does not name; all = the 153 kept items.")
    a("   RECOG and WRITE2: both orders; WRITE4 and LETTER4: at least 3 of 4 rotations; VERIFY: yes for the name and no for the foil; "
      "WRITE2h / VERIFYh: the hard foil, items that have one (unnamed 56, all 67)")
    tab = {}
    for rd in READERS:
        a(f"  {rd}")
        for arm in ARMS:
            if rd not in right.get(arm, {}):
                a(f"    {SHORT[arm]:5s} not run")
                continue
            idsU = unh if rd in ("WRITE2h", "VERIFYh") else unnamed
            idsA = [i for i in keep if i in hd] if rd in ("WRITE2h", "VERIFYh") else keep
            u, al = share(right[arm][rd], idsU), share(right[arm][rd], idsA)
            tab.setdefault(rd, {})[SHORT[arm]] = {"unnamed": u, "all": al}
            extra = ""
            if rd in ("RECOG", "LETTER4") and arm != CLEAN and rd in marg.get(CLEAN, {}):
                ru, ra = retained(marg[arm][rd], marg[CLEAN][rd], unnamed), retained(marg[arm][rd], marg[CLEAN][rd], keep)
                tab[rd][SHORT[arm]]["retained_unnamed"], tab[rd][SHORT[arm]]["retained_all"] = ru, ra
                extra = f" | intact margin kept: unnamed {ci(ru, 2)}, all {ci(ra, 2)}"
            a(f"    {SHORT[arm]:5s} unnamed {ci(u)} | all {ci(al)}{extra}")
    out["table"] = tab
    # readings
    g = lambda rd, arm=J, k="unnamed": ((tab.get(rd, {}).get(SHORT[arm]) or {}).get(k) or {}).get("point")  # noqa: E731
    w2, w2h, l4, v_ = g("WRITE2"), g("WRITE2h"), g("LETTER4"), g("VERIFY")
    l1, l2, l3 = label1(w2, w2h), label2(l4), label3(v_)
    cr, why, note = credence(l1, l2)
    out["readings"] = {"reading1": l1, "reading2": l2, "reading3": l3, "WRITE2": w2, "WRITE2h": w2h, "LETTER4": l4, "VERIFY": v_, "credence_K": cr,
                       "credence_line": why, "credence_note": note}
    a("")
    a("== PRE-REGISTERED READINGS (J, the 77 unnamed items; point estimates against the thresholds; intervals in the table above)")
    a(f"  Reading 1: {l1}  (WRITE2 {f3(w2)}; hard-foil version {f3(w2h)} on the {len(unh)} unnamed items with a hard foil; all 153: WRITE2 {f3(g('WRITE2', k='all'))}, "
      f"hard {f3(g('WRITE2h', k='all'))})")
    a(f"  Reading 2: {l2}  (LETTER4 {f3(l4)}; all 153: {f3(g('LETTER4', k='all'))})")
    a(f"  Reading 3: {l3}  (VERIFY {f3(v_)}; all 153: {f3(g('VERIFY', k='all'))})")
    a(f"  Credence for K: {cr:.2f} (rule line: {why}; was 0.75)" + (f". NOTE: {note}" if note else ""))
    # reported without a rule
    a("")
    a("== Reported without a rule")
    a("  Every reader under rs, Z and LL: the table above.")
    a("  Format kept (share of prompts): written readers one word (NAME, WRITE2, WRITE2h, WRITE4); lettered and yes/no readers letter or yes/no mass > 0.5")
    for arm in ARMS:
        a(f"    {SHORT[arm]:5s} " + ", ".join(f"{rd} {f3(float(np.mean(v)) if v else None)}" for rd, v in fmt.get(arm, {}).items()))
    out["format"] = {SHORT[k]: {rd: float(np.mean(v)) if v else None for rd, v in vv.items()} for k, vv in fmt.items()}
    w4u, w4a = g("WRITE4"), g("WRITE4", k="all")
    a(f"  WRITE4 against Reading 1's thresholds lowered by 0.05 (0.80 with the hard-foil version at 0.75; 0.55): J unnamed WRITE4 {f3(w4u)} -> {label1_lowered(w4u, w2h)}; "
      f"all 153 {f3(w4a)}")
    out["write4_lowered"] = label1_lowered(w4u, w2h)
    a("  What the model writes when a written answer is wrong (prompt level; unnamed items | all items):")
    wk = {}
    for arm in ARMS:
        for rd, lst in wrong.get(arm, {}).items():
            kinds = ("foil", "hard foil", "other listed option", "unlisted word", "empty", "name")
            cu = {k: sum(1 for x in lst if x["kind"] == k and x["item"] in unnamed) for k in kinds}
            ca = {k: sum(1 for x in lst if x["kind"] == k and x["item"] in keep) for k in kinds}
            wk.setdefault(SHORT[arm], {})[rd] = {"unnamed": cu, "all": ca, "examples": [x for x in lst if x["item"] in unnamed][:6]}
            a(f"    {SHORT[arm]:5s} {rd:8s}: " + ", ".join(f"{k} {cu[k]}|{ca[k]}" for k in kinds if ca[k]))
            if arm in (J, Z):
                ex = [x for x in lst if x["item"] in unnamed and x["kind"] in ("unlisted word", "empty")][:4]
                if ex:
                    a("        e.g. " + "; ".join(f"{items[x['item']]['name']} [{', '.join(x['opts'])}] -> {x['text']!r}" for x in ex))
    out["wrong"] = wk
    a("  Written-choice prompts at the answer position, step 0: share with a name / foil first token among the intact top-10 next tokens (and so skipped); "
      "mean number of reset atoms with cosine >= 0.4338 to a name first token's atom, per layer, by band (unnamed | all)")
    lg = {}
    for arm in (J, RS, Z):
        for rd, lst in logs.get(arm, {}).items():
            def mean_band(sub, layers):
                v = [x["al"][str(l)] for x in sub for l in layers if str(l) in x["al"] and x["al"][str(l)] is not None]
                return float(np.mean(v)) if v else None
            su, sa = [x for x in lst if x["item"] in unnamed], [x for x in lst if x["item"] in keep]
            r_ = {"nt10": [float(np.mean([x["nt10"] for x in s])) if s else None for s in (su, sa)],
                  "ft10": [float(np.mean([x["ft10"] for x in s])) if s else None for s in (su, sa)],
                  "aligned": {b: [mean_band(su, ls), mean_band(sa, ls)] for b, ls in BANDS_LOG.items()}}
            lg.setdefault(SHORT[arm], {})[rd] = r_
            a(f"    {SHORT[arm]:3s} {rd:8s}: name in top-10 {f3(r_['nt10'][0])}|{f3(r_['nt10'][1])}, foil in top-10 {f3(r_['ft10'][0])}|{f3(r_['ft10'][1])}; aligned reset "
              + ", ".join(f"{b} {f3(v[0], 2)}|{f3(v[1], 2)}" for b, v in r_["aligned"].items() if v[1] is not None))
    out["top10_log"] = lg
    a("  VERIFY as signal detection (yes = y > 0; hits on the name, false alarms on the foil; log-linear correction) and the continuous d' of y:")
    vd = {}
    for arm in ARMS:
        y = ver.get(arm) or {}
        for lab, ids in (("unnamed", unnamed), ("all", keep)):
            yn = [y[i]["name"] for i in ids if i in y and "name" in y[i]]
            yf = [y[i]["foil"] for i in ids if i in y and "foil" in y[i]]
            if not yn:
                continue
            dp, c = sdt(sum(v > 0 for v in yn), len(yn), sum(v > 0 for v in yf), len(yf))
            v2 = (np.var(yn, ddof=1) + np.var(yf, ddof=1)) / 2 if len(yn) > 1 else float("nan")
            dc = float((np.mean(yn) - np.mean(yf)) / math.sqrt(v2)) if v2 and v2 > 0 else None
            vd.setdefault(SHORT[arm], {})[lab] = {"d": dp, "c": c, "hit": float(np.mean([v > 0 for v in yn])), "fa": float(np.mean([v > 0 for v in yf])), "d_cont": dc}
        if SHORT[arm] in vd:
            a(f"    {SHORT[arm]:5s} " + "; ".join(f"{lab}: hit {f3(v['hit'])}, false alarm {f3(v['fa'])}, d' {f3(v['d'], 2)}, c {f3(v['c'], 2)}, continuous d' {f3(v['d_cont'], 2)}"
                                              for lab, v in vd[SHORT[arm]].items()))
    out["verify_sdt"] = vd
    if "NAME" in right.get(Z, {}) and "NAME" in right.get(J, {}):
        ids = [i for i in keep if i in right[Z]["NAME"] and i in right[J]["NAME"]]
        x = np.array([float(right[Z]["NAME"][i]) - float(right[J]["NAME"][i]) for i in ids])
        pz = boot(lambda ix: float(x[ix].mean()), len(x))
        a(f"  NAME under Z on the 153 items {ci(share(right[Z]['NAME'], keep))} against the mean-target J lesion {ci(share(right[J]['NAME'], keep))}; Z minus J {ci(pz)}")
        out["name_Z_minus_J"] = pz
    tz = (d.get("text", {}).get(Z) or {}).get("chat")
    if tz:
        a(f"  Z on the 300 chat texts: removed norm / activation norm {f3(tz.get('removed'), 4)}, KL {f3(tz.get('kl'), 4)}, first-token change rate (flip) {f3(tz.get('flip'), 4)} "
          "(Run 25 reports for J chat: KL 0.873, flip 0.187, removed 0.041)")
    out["z_text"] = {k: tz.get(k) for k in ("removed", "kl", "flip", "sub_flip", "sub_kl")} if tz else None
    rem = d.get("removed", {})
    a("  Removed norm / activation norm on the readers (step 0, mean): " + "; ".join(f"{SHORT.get(k, k)} " + ", ".join(f"{sn} {f3(v, 4)}" for sn, v in vv.items())
                                                                         for k, vv in rem.items()))
    o4 = d.get("opts4") or {}
    rep = {i: v for i, v in o4.items() if v["third"] not in ("hard", "next_foil")}
    a(f"  Four-option sets where the rule's third option repeated an option already listed (the next item's foil used instead): {len(rep)} items "
      + ", ".join(f"{items[int(i)]['name']}: {v['opts']} ({v['third']})" for i, v in rep.items()))
    out["opts4_repeats"] = rep
    return L, out


def main(argv):
    stage = argv[0] if argv and not argv[0].startswith("--") else "run"
    f = Path(_opt(argv, "--file", str(LW / "run44_parts" / f"qwen27_{stage}.json")))
    d = json.loads(f.read_text())
    b20 = json.loads((LW / "run20_parts" / "qwen27_run_B.json").read_text())
    p25 = LW / "run25_parts" / "qwen27_run_b.json"
    b25 = json.loads(p25.read_text()) if p25.exists() else None
    items = json.loads((HERE / "data" / "anomia_items_v1.json").read_text())["items"]
    L, out = analyse(d, b20, b25, items, "run" if stage.startswith("run") else "smoke")
    if stage.startswith("smoke"):
        A = d["anomia"]
        L.append("")
        L.append("== Smoke: every prompt and answer")
        for sn in ("a_name", "a_recog", "w2", "w2h", "w4", "l4", "ver"):
            S = A.get(sn)
            if not S:
                continue
            for j, p in enumerate(S.get("prompts", [])):
                L.append(f"-- {sn} #{j} row {S['rows'][j]}\n{p}")
                for arm, c in S["conds"].items():
                    o = c.get(str(j))
                    if o is None:
                        continue
                    L.append(f"   {SHORT.get(arm, arm):5s} " + json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in o.items()
                                                                       if k in ("text", "correct", "top", "margin", "z", "l", "y", "mass", "nt10", "ft10", "al")}))
    pre = _opt(argv, "--out-prefix", str(LW / "run44_summary") if stage.startswith("run") else str(LW / "run44_parts" / "qwen27_smoke_summary"))
    Path(pre + ".txt").write_text("\n".join(L) + "\n")
    Path(pre + ".json").write_text(json.dumps(out, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    print("\n".join(L[:400]))


if __name__ == "__main__":
    main(sys.argv[1:])
