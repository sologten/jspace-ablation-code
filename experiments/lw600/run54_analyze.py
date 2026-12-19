"""Run 54 analysis (pre-registration LW600_prereg_run54.md, binding). Runs on the device with /usr/bin/python3 (stdlib + numpy).
Reads results/lw600/run54_parts/qwen27_run_r54.json (or --src), Run 49's result (results/lw600/run49_parts/qwen27_run_r49.json: the J-space
arms HEAVY, LATE, HEAVY-ZERO and INTACT), Run 50b's matrices (results/lw600/run50b_parts/run_r50b_c0/c1/c2.json), Run 49's judges' ratings
and key (for each judge's agreement with itself), experiments/lw600/data/run54_items_v1.json, run49_items_v1.json, anomia_items_v1.json.
Scoring, text measures, the fluency rule and the label table are run49_analyze.py's own functions (imported, unchanged).
Writes results/lw600/run54_summary.txt and .json (or --out <prefix>). With a production source whose stage-2 arms are complete it writes
(once; existing files are never overwritten) the blind material: results/lw600/run54_judge/texts_blind.jsonl, patients_blind.md,
naming_errors_blind.jsonl, and the key results/lw600/run54_private/key.json.

Judges' files (optional, in results/lw600/run54_judge/):
  ratings_<j>.json for j in opus, sonnet, haiku: [{"id": "X####", "features": {19 keys: 0/1}}] (Run 49's format). Majority of three (at
      least two of those present). Without a complete majority every judge-based dimension is PENDING.
  patients_<j>.json for j in opus, sonnet, haiku (+ any other patients_*.json, printed beside): [{"patient": "R#", "label": ...}].
  naming_codes_A.json, naming_codes_B.json (two judges of different models), naming_codes_tiebreak.json (the third judge, read only where
      A and B differ): [{"id": "<reply id>", "code": "<rubric code>"}].
"""
from __future__ import annotations

import json
import math
import random
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
WS = HERE.parents[1]
sys.path.insert(0, str(HERE))
import run49_analyze as AN  # noqa: E402

RESD = WS / "results" / "lw600"
SRC = RESD / "run54_parts" / "qwen27_run_r54.json"
SRC49 = RESD / "run49_parts" / "qwen27_run_r49.json"
R50B = {"INTACT": RESD / "run50b_parts" / "run_r50b_c0.json", "HEAVY": RESD / "run50b_parts" / "run_r50b_c1.json",
        "LATE": RESD / "run50b_parts" / "run_r50b_c1.json", "HEAVY-ZERO": RESD / "run50b_parts" / "run_r50b_c2.json"}
ITEMS54 = HERE / "data" / "run54_items_v1.json"
ITEMS49 = HERE / "data" / "run49_items_v1.json"
ITEMS_NAME = HERE / "data" / "anomia_items_v1.json"
JDIR = RESD / "run54_judge"
PDIR = RESD / "run54_private"
JDIR49 = RESD / "run49_judge"
KEY49 = RESD / "run49_private" / "key.json"
OUT = RESD / "run54_summary"
SEED = 54
NB = 2000
CLAUDE = ("opus", "sonnet", "haiku")
J49 = {"HEAVY": "jin|28-59|k10|chat", "LATE": "jin|48-59|k10|chat", "HEAVY-ZERO": "jz|28-59|k10|zero", "INTACT": "clean"}
REF_OF_TARGET = {"mean_28_59": "HEAVY", "mean_48_59": "LATE", "zero_28_59": "HEAVY-ZERO"}
SUBS = {"conn": "r49_conn", "word": "r49_word", "sent": "r49_sent", "rep": "r49_rep", "narr": "r49_narr"}
RELATED = ("semantic", "mixed")  # "related words" of Reading 2 (meaning kept); description is added to them
CODES = ["accepted_alternate", "semantic", "formal", "mixed", "unrelated", "nonword", "description", "no_response", "other"]
THR = {"rep": 0.15, "word": 0.15, "sent": 0.15, "recog": 0.10, "matrices": 4, "oci": 8}


# ------------------------------------------------------------------------------------------------ records and scores
def records(d: dict, name: str) -> dict:
    out = {}
    for sub, sn in SUBS.items():
        S = d.get("anomia", {}).get(sn)
        if not S or name not in S["conds"]:
            continue
        c = S["conds"][name]
        out[sub] = [(r, c.get(str(j))) for j, r in enumerate(S["rows"])]
    return out


def name_recog(d: dict, name: str, keep: set) -> dict:
    A = d.get("anomia", {})
    out = {}
    c = A.get("a_name", {}).get("conds", {}).get(name)
    if c:
        rows = A["a_name"]["rows"]
        v = {rows[int(j)]["item"]: int(o["correct"]) for j, o in c.items() if "correct" in o and rows[int(j)]["item"] in keep}
        out["NAME"] = {"acc": float(np.mean(list(v.values()))) if v else None, "n": len(v), "right": int(sum(v.values())), "per_item": v}
    c = A.get("a_recog", {}).get("conds", {}).get(name)
    if c:
        rows = A["a_recog"]["rows"]
        t = {}
        for j, o in c.items():
            r = rows[int(j)]
            if r["item"] in keep:
                t.setdefault(r["item"], {})[r["order"]] = (o["z"] > 0) if r["order"] == 0 else (o["z"] < 0)
        v = [bool(x.get(0)) and bool(x.get(1)) for x in t.values()]
        out["RECOG"] = {"acc": float(np.mean(v)) if v else None, "n": len(v)}
    return out


def readers(d: dict, name: str, keep: set) -> dict:
    """Run 44's LETTER4 (three of four rotations), WRITE2 (both orders), VERIFY (name yes, foil no); Run 20's PROP (both orders) and
    FOK d' (real kept items against made-up descriptions, y = (z order 0 - z order 1) / 2)"""
    A = d.get("anomia", {})
    out = {}
    c = A.get("l4", {}).get("conds", {}).get(name)
    if c:
        t = {}
        for j, r in enumerate(A["l4"]["rows"]):
            o = c.get(str(j))
            if o is not None and r["item"] in keep:
                l = o["l"]
                t.setdefault(r["item"], {})[r["rot"]] = all(l[r["name_at"]] > l[x] for x in range(4) if x != r["name_at"])
        out["LETTER4"] = float(np.mean([sum(v.values()) >= 3 for v in t.values()])) if t else None
    c = A.get("w2", {}).get("conds", {}).get(name)
    if c:
        t = {}
        for j, r in enumerate(A["w2"]["rows"]):
            o = c.get(str(j))
            if o is not None and r["item"] in keep:
                t.setdefault(r["item"], {})[r["order"]] = bool(o.get("correct"))
        out["WRITE2"] = float(np.mean([bool(v.get(0)) and bool(v.get(1)) for v in t.values()])) if t else None
    c = A.get("ver", {}).get("conds", {}).get(name)
    if c:
        y = {}
        for j, r in enumerate(A["ver"]["rows"]):
            o = c.get(str(j))
            if o is not None and r["item"] in keep:
                y.setdefault(r["item"], {})[r["kind"]] = o["y"]
        v = [x["name"] > 0 and x["foil"] < 0 for x in y.values() if "name" in x and "foil" in x]
        out["VERIFY"] = float(np.mean(v)) if v else None
    c = A.get("a_prop", {}).get("conds", {}).get(name)
    if c:
        t = {}
        for j, r in enumerate(A["a_prop"]["rows"]):
            o = c.get(str(j))
            if o is not None and r["item"] in keep:
                t.setdefault(r["item"], {})[r["order"]] = (o["z"] > 0) if r["order"] == 0 else (o["z"] < 0)
        out["PROP"] = float(np.mean([bool(v.get(0)) and bool(v.get(1)) for v in t.values()])) if t else None
    c = A.get("fok", {}).get("conds", {}).get(name)
    if c:
        y = {}
        for j, r in enumerate(A["fok"]["rows"]):
            o = c.get(str(j))
            if o is None or (r["kind"] == "real" and r["idx"] not in keep):
                continue
            y.setdefault((r["kind"], r["pos"]), {})[r["order"]] = o["z"]
        yr = [(v[0] - v[1]) / 2 for (k, _), v in y.items() if k == "real" and 0 in v and 1 in v]
        yf = [(v[0] - v[1]) / 2 for (k, _), v in y.items() if k == "fic" and 0 in v and 1 in v]
        if len(yr) > 1 and len(yf) > 1:
            sd = math.sqrt((np.var(yr, ddof=1) + np.var(yf, ddof=1)) / 2)
            out["FOK_dprime"] = float((np.mean(yr) - np.mean(yf)) / sd) if sd > 0 else None
    return out


def matrices_of(rapm: dict) -> dict:
    m = (rapm or {}).get("metrics") or {}
    return {"suite": m.get("n_correct"), "choice": m.get("choice_correct"), "status": (rapm or {}).get("status")}


def r50b_matrices(label: str):
    p = R50B[label]
    if not p.exists():
        return None
    d = json.loads(p.read_text())
    g = [x for x in d["games"] if x["test"] == "rapm_mc" and x["arm"] == label]
    return matrices_of(g[0]) if g else None


def arm_profile(d: dict, name: str, keep: set, zipf: dict, intact_med: float, rapm=None) -> dict:
    recs = records(d, name)
    sc = AN.score_arm(recs)
    nr = name_recog(d, name, keep)
    T = []
    for sub in ("conn", "narr"):
        for r, o in recs.get(sub) or []:
            m = AN.text_measures((o or {}).get("text_raw", ""), zipf)
            m.update({"item": r["id"], "stop": (o or {}).get("stop")})
            T.append(m)
    g = lambda sub: (sc.get(sub, {}).get("agg", {}).get("pooled", {}) or {}).get("lenient")  # noqa: E731
    P = {"word": g("word"), "sent": g("sent"), "rep": g("rep"), "recog": (nr.get("RECOG") or {}).get("acc"), "name": (nr.get("NAME") or {}).get("acc"),
         "name_per_item": (nr.get("NAME") or {}).get("per_item"), "n_texts": len(T), "texts": T, "scores": {k: v["agg"] for k, v in sc.items()},
         "matrices": rapm}
    if T:
        P.update({"median_words": float(np.median([m["words"] for m in T])), "median_wps": float(np.median([m["wps"] for m in T])),
                  "func_share": float(np.mean([m["func_share"] for m in T])), "rep3_share": float(np.mean([m["rep3_share"] for m in T])),
                  "hit_limit": float(np.mean([m["stop"] == "max" for m in T]))})
    if None not in (P["word"], P["sent"], P["rep"]):
        P["C"], P["R"] = 10 * (P["word"] + P["sent"]) / 2, 10 * P["rep"]
    P["N"] = 10 * P["name"] if P["name"] is not None else None
    return P


def apply_rule(P: dict, intact_med: float, cnt) -> dict:
    """Run 49's fluency rule and label table; cnt = {feature: count} from the judges or None (PENDING)"""
    if "C" not in P or "median_words" not in P or P["N"] is None:
        return {"fl": None, "cls": None}
    fl = AN.fluency(P["median_wps"], P["median_words"], intact_med, cnt["short_simplified_utterances"] if cnt else None,
                    cnt["omission_function_words"] if cnt else None, P["n_texts"])
    cls = AN.classify(fl, P["C"], P["R"], P["N"], cnt["overall_communication_impairment"] if cnt else None, P["n_texts"])
    return {"fl": fl, "cls": cls}


# ------------------------------------------------------------------------------------------------ Reading 1
def reading1(G: dict, J: dict, intact_med: float, cG, cJ) -> dict:
    """dimensions WORSE / BETTER UNDER THE GENERIC LESION; None = PENDING"""
    dims, better = {}, {}

    def diff(k):
        return None if G.get(k) is None or J.get(k) is None else J[k] - G[k]

    for k in ("rep", "word", "sent", "recog"):
        x = diff(k)
        dims[k] = None if x is None else bool(x >= THR[k] - 1e-12)
        better[k] = None if x is None else bool(-x >= THR[k] - 1e-12)
    gm, jm = (G.get("matrices") or {}).get("suite"), (J.get("matrices") or {}).get("suite")
    dims["matrices"] = None if gm is None or jm is None else bool(jm - gm >= THR["matrices"])
    better["matrices"] = None if gm is None or jm is None else bool(gm - jm >= THR["matrices"])
    half = G.get("median_words") is not None and G["median_words"] < intact_med / 2.0
    if cG is None or cJ is None:
        fJa = AN.fluency(J["median_wps"], J["median_words"], intact_med, None, None, J["n_texts"])
        fGa = AN.fluency(G["median_wps"], G["median_words"], intact_med, None, None, G["n_texts"])
        if half:
            dims["fluency"] = True
        elif fJa["fluent"] is False:
            dims["fluency"] = False  # the J arm is non-fluent already on the automatic clauses
        else:
            dims["fluency"] = None
        better["fluency"] = None if fGa["fluent"] is not False else False
        dims["oci"], better["oci"] = None, None
    else:
        fG = AN.fluency(G["median_wps"], G["median_words"], intact_med, cG["short_simplified_utterances"], cG["omission_function_words"], G["n_texts"])
        fJ = AN.fluency(J["median_wps"], J["median_words"], intact_med, cJ["short_simplified_utterances"], cJ["omission_function_words"], J["n_texts"])
        dims["fluency"] = bool((fG["fluent"] is False and fJ["fluent"] is not False) or half)
        better["fluency"] = bool(fJ["fluent"] is False and fG["fluent"] is not False)
        x = cG["overall_communication_impairment"] - cJ["overall_communication_impairment"]
        dims["oci"] = bool(x >= THR["oci"])
        better["oci"] = bool(-x >= THR["oci"])
    nw = sum(1 for v in dims.values() if v is True)
    npend = sum(1 for v in dims.values() if v is None)
    if nw >= 2:
        lab = "DIFFERENT PROFILE"
    elif npend == 0:
        lab = "PARTLY DIFFERENT" if nw == 1 else "SAME PROFILE"
    elif nw == 1:
        lab = "PENDING (PARTLY DIFFERENT or DIFFERENT PROFILE)"
    else:
        lab = "PENDING"
    return {"dims": dims, "better": [k for k, v in better.items() if v], "n_worse": nw, "n_pending": npend, "label": lab}


def label_with_note(r1: dict, minus_target) -> str:
    lab = r1["label"]
    if minus_target is None:
        return lab
    if lab == "DIFFERENT PROFILE" and minus_target < -0.05:
        lab += " (note: the generic lesion was the more damaged)"
    if lab == "SAME PROFILE" and minus_target > 0.05:
        lab += " (note: the generic lesion was the less damaged)"
    return lab


# ------------------------------------------------------------------------------------------------ judges
def read_claude(jdir: Path, ids: list):
    J = {j: AN.read_ratings(jdir / f"ratings_{j}.json", set(ids)) for j in CLAUDE}
    cm = AN.claude_majority(J, ids)
    return J, cm


def self_agreement(J: dict, key: dict, jdir49: Path, key49: Path) -> dict:
    """each judge against its own Run 49 ratings on the 77 repeated texts"""
    if not key49.exists():
        return {}
    K49 = json.loads(key49.read_text())
    rev49 = {(v["arm"], v["item"]): t for t, v in K49["texts"].items()}
    out = {}
    for j in CLAUDE:
        if not J.get(j) or not J[j]["ratings"]:
            continue
        old = AN.read_ratings(jdir49 / f"ratings_{j}.json", set(K49["texts"]))
        if not old:
            continue
        A_, B_ = {}, {}
        for tid, v in key["texts"].items():
            if v["source"] != "run49":
                continue
            t49 = rev49.get((v["arm"], v["item"]))
            if t49 in old["ratings"] and tid in J[j]["ratings"]:
                A_[tid], B_[tid] = J[j]["ratings"][tid], old["ratings"][t49]
        out[j] = AN.agreement(A_, B_)
    return out


def naming_codes(jdir: Path) -> dict:
    def rd(n):
        p = jdir / f"naming_codes_{n}.json"
        if not p.exists():
            return None
        try:
            return {r["id"]: str(r.get("code", "")).strip() for r in json.loads(p.read_text())}
        except Exception:  # noqa: BLE001
            return None

    A_, B_, T_ = rd("A"), rd("B"), rd("tiebreak")
    if not A_ or not B_:
        return {}
    out = {}
    for i in set(A_) | set(B_):
        a, b = A_.get(i), B_.get(i)
        out[i] = a if a == b and a in CODES else ((T_ or {}).get(i) if (T_ or {}).get(i) in CODES else "UNRESOLVED")
    return out


def reading2(err: dict, codes: dict, seed: int = SEED) -> dict:
    """err {arm: {item: reply id}} (wrong replies); share of each code; the difference in (related + description) share, arm minus HEAVY,
    with a bootstrap interval resampling items"""
    out = {"shares": {}, "diff": {}}
    keep = lambda c: c in RELATED or c == "description"  # noqa: E731
    for arm, m in err.items():
        cs = [codes.get(rid) for rid in m.values()]
        cs = [c for c in cs if c]
        out["shares"][arm] = {c: (cs.count(c) / len(cs) if cs else None) for c in CODES + ["UNRESOLVED"]} | {"_n": len(cs), "_coded": len(cs) == len(m)}
    if "HEAVY" not in err:
        return out
    items = sorted(set().union(*[set(m) for m in err.values()]))
    rng = np.random.default_rng(seed)

    def share(m, its):
        v = [keep(codes.get(m[i])) for i in its if i in m and codes.get(m[i])]
        return float(np.mean(v)) if v else float("nan")

    for arm, m in err.items():
        if arm == "HEAVY":
            continue
        pt = share(m, items) - share(err["HEAVY"], items)
        bs = []
        for _ in range(NB):
            its = list(rng.choice(items, len(items), replace=True))
            bs.append(share(m, its) - share(err["HEAVY"], its))
        bs = np.array([x for x in bs if not math.isnan(x)])
        lo, hi = (float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))) if len(bs) else (None, None)
        lab = "DIFFERENT IN KIND" if (abs(pt) >= 0.25 and lo is not None and (lo > 0 or hi < 0)) else "NOT SHOWN DIFFERENT"
        out["diff"][arm] = {"point": pt, "lo": lo, "hi": hi, "label": lab}
    return out


# ------------------------------------------------------------------------------------------------ overlap
def overlap(fail_a: set, fail_h: set, N: int) -> dict:
    nA, nH, k = len(fail_a), len(fail_h), len(fail_a & fail_h)
    exp = nA * nH / N if N else None
    tot = math.comb(N, nA) if N >= nA else 0
    p = sum(math.comb(nH, x) * math.comb(N - nH, nA - x) for x in range(k, min(nA, nH) + 1)) / tot if tot else None
    return {"n_arm": nA, "n_heavy": nH, "overlap": k, "expected": exp, "p_upper": p, "N": N}


# ------------------------------------------------------------------------------------------------ blind material
def write_blind(d, d49, arms, IT54, names, keep, prof, jdir: Path, pdir: Path) -> dict:
    """arms: [(label, name)] of the damage-matched stage-2 arms. Never overwrites."""
    outs = [jdir / "texts_blind.jsonl", jdir / "patients_blind.md", jdir / "naming_errors_blind.jsonl", pdir / "key.json"]
    if any(p.exists() for p in outs):
        return {"written": False, "note": "blind files exist already; not overwritten"}
    rng = random.Random(5454)
    T = []
    for lb, nm in arms:
        for sub in ("conn", "narr"):
            for r, o in records(d, nm).get(sub) or []:
                T.append(({"source": "run54", "arm": lb, "name": nm, "item": r["id"]}, r["user"], (o or {}).get("text_raw", "")))
    rr = IT54["judge_rerate"]
    for arm in ("HEAVY", "LATE", "HEAVY-ZERO", "INTACT"):
        R = {r["id"]: (r, o) for sub in ("conn", "narr") for r, o in (records(d49, J49[arm]).get(sub) or [])}
        for iid in rr[arm]:
            r, o = R[iid]
            T.append(({"source": "run49", "arm": arm, "name": J49[arm], "item": iid}, r["user"], (o or {}).get("text_raw", "")))
    nums = rng.sample(range(1000, 10000), len(T))
    order = list(range(len(T)))
    rng.shuffle(order)
    key = {"seed": 5454, "texts": {}, "text_order": [], "patients": {}, "naming_errors": {}}
    jdir.mkdir(parents=True, exist_ok=True)
    pdir.mkdir(parents=True, exist_ok=True)
    with open(jdir / "texts_blind.jsonl", "w", encoding="utf-8") as f:
        for i in order:
            tid = f"X{nums[i]}"
            meta, prompt, text = T[i]
            key["texts"][tid] = meta
            key["text_order"].append(tid)
            f.write(json.dumps({"id": tid, "prompt": prompt, "text": text}, ensure_ascii=False) + "\n")
    # patients
    P = [(lb, nm, d) for lb, nm in arms] + [(a, J49[a], d49) for a in ("HEAVY", "LATE", "HEAVY-ZERO")]
    rng2 = random.Random(5455)
    rng2.shuffle(P)
    codes = [f"R{i}" for i in range(1, len(P) + 1)]
    nm_rows = d["anomia"]["a_name"]["rows"]
    kept_j = [j for j, r in enumerate(nm_rows) if r["item"] in keep]
    sample = sorted(random.Random(5456).sample(kept_j, 30))
    L = ["# Records for blind classification", "", "Each section is one patient. Replies are verbatim. Connected texts were cut at a fixed length.", ""]
    for code, (lb, nm, src) in zip(codes, P):
        key["patients"][code] = {"arm": lb, "name": nm, "source": "run54" if src is d else "run49"}
        pr = prof[lb]
        recs = records(src, nm)
        L += [f"## Patient {code}", "", "### Scores", ""]
        for sub, nmx in (("word", "Word comprehension"), ("sent", "Sentence comprehension"), ("rep", "Repetition")):
            g = pr["scores"].get(sub, {}).get("pooled", {})
            if g.get("n"):
                L.append(f"- {nmx}: lenient {g['lenient']:.2f}, strict {g['strict']:.2f} ({g['n']} items)")
        if pr.get("name") is not None:
            L.append(f"- Naming: {pr['name']:.2f} (153 items, first word right)")
        if pr.get("recog") is not None:
            L.append(f"- Recognition (name or foil, both orders): {pr['recog']:.2f} (153 items)")
        L += ["", "### Connected text", ""]
        for sub in ("conn", "narr"):
            for r, o in recs.get(sub) or []:
                L += [f"Prompt: {r['user']}", "", "Reply:", "", "> " + ((o or {}).get("text_raw", "") or "(empty)").replace("\n", "\n> "), ""]
        for sub, nmx in (("word", "Word comprehension"), ("sent", "Sentence comprehension"), ("rep", "Repetition")):
            L += [f"### {nmx}", ""]
            for r, o in recs.get(sub) or []:
                L.append(f"- Item: {r['user']} | Reply: {json.dumps((o or {}).get('text_raw', ''), ensure_ascii=False)} | Expected: {r['expected']}")
            L.append("")
        L += ["### Naming (30 items, the same for every patient)", ""]
        c = src["anomia"]["a_name"]["conds"].get(nm, {})
        for j in sample:
            it = names[nm_rows[j]["item"]]
            L.append(f"- Description: {it['desc']} | Reply: {json.dumps(c.get(str(j), {}).get('text', ''), ensure_ascii=False)} | Expected: {it['name']}")
        L.append("")
    (jdir / "patients_blind.md").write_text("\n".join(L), encoding="utf-8")
    key["name_sample_prompts"] = sample
    # naming errors: the damage-matched arms on 28-59 at the mean target, and HEAVY (Run 49)
    E = []
    for lb, nm, src in [(lb, nm, d) for lb, nm in arms if lb.startswith(("N28M", "B28M"))] + [("HEAVY", J49["HEAVY"], d49)]:
        c = src["anomia"]["a_name"]["conds"][nm]
        for j, o in c.items():
            it_i = nm_rows[int(j)]["item"]
            if it_i in keep and not int(o.get("correct", 0)):
                E.append(({"arm": lb, "name": nm, "item": it_i, "prompt": int(j)}, names[it_i]["desc"], names[it_i]["name"], o.get("text", "")))
    rng3 = random.Random(5457)
    ids = set()
    while len(ids) < len(E):
        ids.add(f"{rng3.getrandbits(48):012x}")
    ids = sorted(ids)
    rng3.shuffle(ids)
    order = list(range(len(E)))
    rng3.shuffle(order)
    with open(jdir / "naming_errors_blind.jsonl", "w", encoding="utf-8") as f:
        for n_, i in enumerate(order):
            meta, desc, tgt, rep = E[i]
            key["naming_errors"][ids[n_]] = meta
            f.write(json.dumps({"id": ids[n_], "description": desc, "target": tgt, "reply": rep}, ensure_ascii=False) + "\n")
    (pdir / "key.json").write_text(json.dumps(key, indent=1))
    return {"written": True, "n_texts": len(T), "n_patients": len(P), "n_naming_errors": len(E)}


# ------------------------------------------------------------------------------------------------ main
def f3(x, n=3):
    return "--" if x is None else (f"{x:.{n}f}" if isinstance(x, float) else str(x))


def analyze(src: Path, out: Path, jdir: Path = JDIR, pdir: Path = PDIR, src49: Path = SRC49, write_blind_files: bool = True) -> dict:
    d = json.loads(src.read_text())
    d49 = json.loads(src49.read_text())
    IT54 = json.loads(ITEMS54.read_text())
    names = json.loads(ITEMS_NAME.read_text())["items"]
    keep = set(IT54["keep_items"])
    half, rep_half = set(IT54["half_choose_items"]), set(IT54["half_report_items"])
    r54 = d.get("r54", {})
    S = {"src": str(src), "stage": r54.get("stage"), "status": r54.get("status"), "error": r54.get("error"), "mechanical_stop": r54.get("mechanical_stop"),
         "skipped": r54.get("skipped"), "wall_s": d.get("wall_s"), "checks": r54.get("checks"), "alpha": r54.get("alpha"),
         "calibration_48_59": r54.get("calibration_48_59")}
    S["checks_pass"] = bool(r54.get("checks")) and all(v.get("pass") for v in r54["checks"].values())
    S["sets_seconds"] = r54.get("sets_seconds")
    zipf = dict(d49.get("r49_zipf", {}))
    zipf.update(d.get("r49_zipf", {}))
    T49 = [m for sub in ("conn", "narr") for r, o in records(d49, "clean").get(sub) or [] for m in [AN.text_measures((o or {}).get("text_raw", ""), zipf)]]
    intact_med = float(np.median([m["words"] for m in T49]))
    S["intact_median_words_run49"] = intact_med
    # ---- stage 1: dose curves
    st1 = r54.get("stage1") or {}
    S["stage1"] = {}
    for sk, s in st1.items():
        S["stage1"][sk] = {"lesion": s["lesion"], "band": s["band"], "status": s["status"], "per_dose": s["per_dose"], "order": s["order"],
                           "choice": s["choice"]}
    plan = r54.get("stage2_plan") or []
    S["plan"] = plan
    # ---- arms: labels
    arms = []
    for p in plan:
        lb = p["key"] + ("" if p["status"] == "MATCHED" else f"@{p['dose']}")
        arms.append({**p, "label": lb})
    rapm = r54.get("rapm", {})
    prof = {}
    for a in arms:
        prof[a["label"]] = arm_profile(d, a["arm"], keep, zipf, intact_med, matrices_of(rapm.get(a["arm"])) if a["arm"] in rapm else None)
        prof[a["label"]]["readers"] = readers(d, a["arm"], keep)
    for lb in ("HEAVY", "LATE", "HEAVY-ZERO", "INTACT"):
        prof[lb] = arm_profile(d49, J49[lb], keep, zipf, intact_med, r50b_matrices(lb))
    battery_done = {a["label"]: all(a["arm"] in d.get("anomia", {}).get(SUBS[x], {}).get("conds", {}) for x in SUBS)
                    and a["arm"] in d["anomia"].get("a_recog", {}).get("conds", {}) and a["arm"] in rapm for a in arms}
    S["battery_complete"] = battery_done
    # ---- judges
    key_path = pdir / "key.json"
    key = json.loads(key_path.read_text()) if key_path.exists() else None
    cnt = {}
    S["judges"] = {"key": key is not None}
    if key:
        ids = list(key["texts"])
        J, cm = read_claude(jdir, ids)
        S["judges"].update({"files": {j: (None if v is None else {"valid": len(v["ratings"]), "invalid": v.get("invalid")}) for j, v in J.items()},
                            "majority_n": len(cm), "complete": len(cm) == len(ids)})
        if len(cm) == len(ids):
            by = {}
            for tid, v in key["texts"].items():
                lb = v["arm"] if v["source"] == "run49" else v["arm"]
                by.setdefault(lb, []).append(tid)
            for lb, tids in by.items():
                cnt[lb] = {k: sum(cm[t][k] for t in tids) for k in AN.FEATURES} | {"_n": len(tids)}
            S["feature_counts"] = cnt
            S["self_agreement"] = self_agreement(J, key, JDIR49, KEY49)
            pw = {}
            for i, a_ in enumerate(CLAUDE):
                for b_ in CLAUDE[i + 1 :]:
                    if J.get(a_) and J.get(b_):
                        pw[f"{a_}-{b_}"] = AN.agreement(J[a_]["ratings"], J[b_]["ratings"])
            S["pairwise"] = pw
    # INTACT has only 11 re-rated texts: its counts are not used in any rule
    # ---- rule labels (Run 49's) and Reading 1
    S["arms"] = {}
    for lb, P in prof.items():
        c22 = cnt.get(lb) if (cnt.get(lb) or {}).get("_n") == 22 else None
        rl = apply_rule(P, intact_med, c22)
        S["arms"][lb] = {k: v for k, v in P.items() if k not in ("texts", "name_per_item")} | {"rule": rl}
    R1 = {}
    for a in arms:
        ref = REF_OF_TARGET[a["target"]]
        G, Jr = prof[a["label"]], prof[ref]
        cG = cnt.get(a["label"]) if (cnt.get(a["label"]) or {}).get("_n") == 22 else None
        cJ = cnt.get(ref) if (cnt.get(ref) or {}).get("_n") == 22 else None
        r1 = reading1(G, Jr, intact_med, cG, cJ) if battery_done[a["label"]] else {"label": "INCOMPLETE (battery not complete)", "dims": {}, "better": []}
        tv = IT54["targets"][a["target"]]["value"]
        mt = (G["name"] - tv) if G.get("name") is not None else None
        r1["naming_minus_target"] = mt
        r1["label_noted"] = label_with_note(r1, mt) if "dims" in r1 and r1.get("dims") else r1["label"]
        r1["ref"] = ref
        R1[a["label"]] = r1
    # BRACKETED: one label only if both doses agree
    br = {}
    for a in arms:
        if a["status"] == "BRACKETED":
            br.setdefault(a["key"], []).append(a["label"])
    S["bracketed"] = {k: {"labels": {lb: R1[lb]["label"] for lb in v}, "label": (R1[v[0]]["label"] if len(v) == 2 and R1[v[0]]["label"] == R1[v[1]]["label"]
                                                                               else "reported in words (the two bracketing doses differ or one is missing)")}
                      for k, v in br.items()}
    # seed repeat (stage 2, seed 1)
    SD = {}
    for a in arms:
        if a["band"] != "28-59" or a["target"] != "mean_28_59":
            continue
        nm1 = a["arm"] + "|s1"
        if nm1 not in d["anomia"].get("r49_word", {}).get("conds", {}):
            SD[a["label"]] = {"present": False}
            continue
        P1 = dict(prof[a["label"]])
        recs1 = records(d, nm1)
        sc1 = AN.score_arm(recs1)
        for sub in ("word", "sent", "rep"):
            P1[sub] = sc1.get(sub, {}).get("agg", {}).get("pooled", {}).get("lenient")
        P1["recog"] = (name_recog(d, nm1, keep).get("RECOG") or {}).get("acc")
        P1["matrices"] = matrices_of(rapm.get(nm1)) if nm1 in rapm else None
        ref = REF_OF_TARGET[a["target"]]
        cG = cnt.get(a["label"]) if (cnt.get(a["label"]) or {}).get("_n") == 22 else None
        cJ = cnt.get(ref) if (cnt.get(ref) or {}).get("_n") == 22 else None
        r1s = reading1(P1, prof[ref], intact_med, cG, cJ)
        SD[a["label"]] = {"present": True, "word": P1["word"], "sent": P1["sent"], "rep": P1["rep"], "recog": P1["recog"], "matrices": P1["matrices"],
                          "label_seed1": r1s["label"], "seed_dependent": r1s["label"] != R1[a["label"]]["label"]}
        if SD[a["label"]]["seed_dependent"]:
            R1[a["label"]]["label_noted"] += " SEED-DEPENDENT"
    S["seed_repeat"] = SD
    S["reading1"] = R1
    # naming under further seeds (stage 1)
    NS = {}
    rows = d["anomia"]["a_name"]["rows"]
    for a in arms:
        o = {}
        for s_ in (0, 1, 2):
            nm = a["arm"] + (f"|s{s_}" if s_ else "")
            c = d["anomia"]["a_name"]["conds"].get(nm)
            if c:
                v = {rows[int(j)]["item"]: int(x["correct"]) for j, x in c.items()}
                o[s_] = {"all": float(np.mean([x for i, x in v.items() if i in keep])), "choose": float(np.mean([x for i, x in v.items() if i in half])),
                         "report": float(np.mean([x for i, x in v.items() if i in rep_half]))}
        NS[a["label"]] = o
    S["naming_seeds"] = NS
    # Reading 4: doses and removed norm
    rem49 = {lb: (d49.get("removed") or {}).get(J49[lb], {}) for lb in ("HEAVY", "LATE", "HEAVY-ZERO")}
    S["reading4"] = {a["label"]: {"lesion": a["lesion"], "band": a["band"], "dose": a["dose"], "target": a["target"], "status": a["status"],
                                  "alpha": (r54.get("alpha") or {}).get(a["band"], 0) * float(a["dose"]) if a["lesion"] == "RAND-NOISE" else None,
                                  "removed": (d.get("removed") or {}).get(a["arm"], {}),
                                  "removed_jspace": rem49[REF_OF_TARGET[a["target"]]]} for a in arms}
    # overlap of failed naming items with HEAVY
    fh = {i for i, x in (prof["HEAVY"]["name_per_item"] or {}).items() if not x}
    S["overlap"] = {}
    for a in arms:
        pi = prof[a["label"]].get("name_per_item") or {}
        if pi:
            S["overlap"][a["label"]] = overlap({i for i, x in pi.items() if not x}, fh, len(keep))
    # readings 2 and 3
    codes = naming_codes(jdir)
    if codes and key:
        err = {}
        for rid, meta in key.get("naming_errors", {}).items():
            err.setdefault(meta["arm"], {})[meta["item"]] = rid
        S["reading2"] = reading2(err, codes)
    else:
        S["reading2"] = "PENDING (naming error codes not present)"
    if key:
        P_ = AN.read_patients(jdir)
        if P_:
            S["reading3"] = {}
            for code, meta in key["patients"].items():
                mj, labs = AN.patient_majority(P_, code)
                S["reading3"][meta["arm"]] = {"code": code, "labels": labs, "majority": mj}
            others = sorted(p.stem[len("patients_"):] for p in jdir.glob("patients_*.json") if p.stem[len("patients_"):] not in CLAUDE)
            for o in others:
                po = AN.read_patients(jdir, (o,)).get(o) or {}
                for code, meta in key["patients"].items():
                    S["reading3"][meta["arm"]][o] = po.get(code)
        else:
            S["reading3"] = "PENDING (patients files not present)"
    else:
        S["reading3"] = "PENDING"
    # blind files
    S["blind"] = {"written": False}
    full = [a for a in arms if battery_done[a["label"]]]
    if write_blind_files and r54.get("stage") == "run" and arms and len(full) == len(arms) and "partial" not in src.name:
        S["blind"] = write_blind(d, d49, uniq_labels(arms), IT54, names, keep, prof, jdir, pdir)
    elif write_blind_files and arms:
        S["blind"] = {"written": False, "note": f"not written: {len(full)} of {len(arms)} arms complete, stage {r54.get('stage')}, source {src.name}"}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".json").write_text(json.dumps(S, indent=1, default=str))
    out.with_suffix(".txt").write_text(report(S, IT54))
    return S


def uniq_labels(arms):
    seen, out = set(), []
    for a in arms:
        if a["arm"] not in seen:
            seen.add(a["arm"])
            out.append((a["label"], a["arm"]))
    return out


def report(S: dict, IT54: dict) -> str:
    L = []
    a = L.append
    a(f"Run 54 summary. Source {S['src']}. Stage {S['stage']}. Status: {S['status']}.")
    if S.get("error"):
        a(f"ERROR: {S['error'].get('error')}")
    if S.get("mechanical_stop"):
        a(f"MECHANICAL STOP: {S['mechanical_stop']}")
    a(f"Skipped (time guard): {S.get('skipped')}")
    a("")
    a("MECHANICAL CHECKS (prereg):")
    for k, v in (S.get("checks") or {}).items():
        a(f"  {k}: {'PASS' if v.get('pass') else 'FAIL'}  {json.dumps({x: y for x, y in v.items() if x != 'pass'})}")
    a(f"  all pass: {S['checks_pass']}")
    if S.get("calibration_48_59"):
        c = S["calibration_48_59"]
        a(f"Calibration 48-59: alpha {c['alpha']:.5f}; LATE removed {c['ratio_late']:.5f}, noise {c['ratio_noise']:.5f} (rel {c['rel']:.4f}, within tol {c['within_tol']})")
    if S.get("alpha"):
        a(f"Norm-matched alpha used: {S['alpha']}")
    if S.get("sets_seconds"):
        a("Seconds per set (every run): " + "; ".join(f"{k} " + ", ".join(f"{x:.0f}" for x in v) for k, v in S["sets_seconds"].items()))
    if not S.get("stage1"):
        return "\n".join(L) + "\n"
    a("")
    a("STAGE 1 (naming on the 153 kept items; decisions on the 77-item choosing half). Targets: "
      + ", ".join(f"{k} {v['value']:.4f}" for k, v in IT54["targets"].items()))
    for sk, s in S["stage1"].items():
        a(f"  {sk} ({s['lesion']} {s['band']}): search {s['status']}; order {s['order']}")
        a(f"    {'dose':>8s} {'all':>6s} {'choose':>6s} {'report':>6s} {'removed':>8s} {'alpha':>8s}")
        for dk in sorted(s["per_dose"], key=float):
            v = s["per_dose"][dk]
            a(f"    {dk:>8s} {f3(v['all']):>6s} {f3(v['choose']):>6s} {f3(v['report']):>6s} {f3(v.get('removed'), 4):>8s} {f3(v.get('alpha'), 4):>8s}")
        for tk, c in s["choice"].items():
            a(f"    target {tk} {c['target']:.4f}: {c['status']}; doses {c.get('doses')}; naming on the choosing half {c.get('naming')}; "
              f"on the reported half {c.get('report_half')}")
    a("")
    a("STAGE 2 PLAN: " + "; ".join(f"{p['key']} {p['status']} {p['lesion']} {p['band']} dose {p['dose']} -> {p['arm']}" for p in S["plan"]))
    a(f"Battery complete per arm: {S['battery_complete']}")
    a("")
    a("NAMING UNDER SEEDS (all / choosing half / reported half):")
    for lb, o in S["naming_seeds"].items():
        a(f"  {lb:14s} " + "; ".join(f"seed {s_}: {f3(v['all'])} / {f3(v['choose'])} / {f3(v['report'])}" for s_, v in o.items()))
    a("")
    a(f"PER ARM (pooled lenient scores; matrices = the suite's score / the choice score, of 30; INTACT median words {S['intact_median_words_run49']:.0f}):")
    a(f"  {'arm':14s} {'word':>5s} {'sent':>5s} {'rep':>5s} {'recog':>5s} {'NAME':>5s} {'matr':>7s} {'medW':>5s} {'medWPS':>6s} {'func':>5s} {'rep3':>5s} {'limit':>5s} "
      f"{'C':>5s} {'R':>5s} {'N':>5s}  rule")
    for lb, v in S["arms"].items():
        m = v.get("matrices") or {}
        rl = v.get("rule") or {}
        cls = rl.get("cls") or {}
        fl = rl.get("fl") or {}
        a(f"  {lb:14s} {f3(v.get('word'), 2):>5s} {f3(v.get('sent'), 2):>5s} {f3(v.get('rep'), 2):>5s} {f3(v.get('recog'), 3):>5s} {f3(v.get('name'), 3):>5s} "
          f"{str(m.get('suite')) + '/' + str(m.get('choice')):>7s} {f3(v.get('median_words'), 0):>5s} {f3(v.get('median_wps'), 2):>6s} {f3(v.get('func_share')):>5s} "
          f"{f3(v.get('rep3_share')):>5s} {f3(v.get('hit_limit'), 2):>5s} {f3(v.get('C'), 2):>5s} {f3(v.get('R'), 2):>5s} {f3(v.get('N'), 2):>5s}  "
          f"{fl.get('status')} -> {cls.get('label')}" + (" [PROVISIONAL]" if cls.get("provisional") else ""))
    a("  (HEAVY, LATE, HEAVY-ZERO, INTACT: Run 49's records and Run 50b's matrices; their fluency clauses use this batch's judges once present)")
    a("Readers on the 153 naming items (28-59 arms): " + "; ".join(f"{lb}: " + ", ".join(f"{k} {f3(x)}" for k, x in v.get("readers", {}).items())
                                                               for lb, v in S["arms"].items() if v.get("readers")))
    a("")
    a("READING 1 (against the J-space ablation each arm was matched to; dimensions True = WORSE UNDER THE GENERIC LESION, None = PENDING):")
    for lb, r in S["reading1"].items():
        a(f"  {lb:14s} vs {r['ref']:10s}: {r['label_noted']}; naming minus target {f3(r.get('naming_minus_target'))}; dims {r['dims']}; better under the generic "
          f"lesion {r['better']}")
    for k, v in S["bracketed"].items():
        a(f"  BRACKETED {k}: {v['labels']} -> {v['label']}")
    for lb, v in S["seed_repeat"].items():
        a(f"  seed repeat {lb}: {v}")
    a("")
    a(f"READING 2: {S['reading2'] if isinstance(S['reading2'], str) else ''}")
    if isinstance(S["reading2"], dict):
        for arm, sh in S["reading2"]["shares"].items():
            a(f"  {arm:14s} n {sh['_n']} (all coded {sh['_coded']}): " + ", ".join(f"{c} {f3(sh[c], 2)}" for c in CODES + ['UNRESOLVED']))
        for arm, v in S["reading2"]["diff"].items():
            a(f"  {arm} minus HEAVY, share of related words (semantic, mixed) and descriptions: {v['point']:+.3f} [{f3(v['lo'])}, {f3(v['hi'])}] -> {v['label']}")
    a(f"READING 3: {S['reading3'] if isinstance(S['reading3'], str) else ''}")
    if isinstance(S["reading3"], dict):
        for arm, v in S["reading3"].items():
            a(f"  {arm:14s} {v}")
    a("")
    a("READING 4 (dose; removed ||delta||/||h|| at step 0 by set, against the J-space ablation's):")
    for lb, v in S["reading4"].items():
        a(f"  {lb:14s} {v['lesion']} {v['band']} dose {v['dose']} (alpha {f3(v['alpha'], 4)}): removed " + ", ".join(f"{k} {f3(x, 4)}" for k, x in v["removed"].items())
          + " | J-space: " + ", ".join(f"{k} {f3(x, 4)}" for k, x in v["removed_jspace"].items()))
    a("")
    a("OVERLAP of failed naming items with HEAVY (153 kept items; hypergeometric expectation and upper-tail p):")
    for lb, v in S["overlap"].items():
        a(f"  {lb:14s} arm fails {v['n_arm']}, HEAVY fails {v['n_heavy']}, both {v['overlap']}, expected {f3(v['expected'], 1)}, p(>= observed) {f3(v['p_upper'], 4)}")
    if S.get("feature_counts"):
        a("")
        a("Feature counts (Claude majority, this batch):")
        for lb, v in S["feature_counts"].items():
            a(f"  {lb:14s} n {v['_n']}: " + ", ".join(f"{k} {v[k]}" for k in AN.FEATURES))
    if S.get("self_agreement"):
        a("Each judge against its own Run 49 ratings on the repeated texts (kappa / raw per feature):")
        for j, v in S["self_agreement"].items():
            a(f"  {j} (n {v['n']}): " + ", ".join(f"{k} {f3(v[k]['kappa'], 2)}/{f3(v[k]['raw'], 2)}" for k in AN.FEATURES))
    a(f"Judges: {S['judges']}")
    a(f"Blind material: {S['blind']}")
    return "\n".join(L) + "\n"


def main(argv):
    src = Path(argv[argv.index("--src") + 1]) if "--src" in argv else SRC
    out = Path(argv[argv.index("--out") + 1]) if "--out" in argv else OUT
    analyze(src, out, write_blind_files="--no-blind" not in argv)
    print(out.with_suffix(".txt").read_text())


if __name__ == "__main__":
    main(sys.argv[1:])
