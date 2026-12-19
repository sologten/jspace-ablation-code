"""Run 49 analysis (pre-registration LW600_prereg_run49.md and its addendum LW600_prereg_run49_addendum.md, both binding).
Runs on the device with /usr/bin/python3 (stdlib + numpy). Reads results/lw600/run49_parts/qwen27_run_r49.json (or --src), Run 44's
results/lw600/run44_parts/qwen27_run.json (the anchors), experiments/lw600/data/run49_items_v1.json and anomia_items_v1.json.
Writes results/lw600/run49_summary.txt and .json (or --out <prefix>), and (production source with every arm complete) the blind
material for the judges: results/lw600/run49_judge/texts_blind.jsonl, results/lw600/run49_judge/patients_blind.md and the key
results/lw600/run49_private/key.json (fixed seed, deterministic; the orchestrator's files in run49_judge are never touched).

Judges (optional files in results/lw600/run49_judge/):
  ratings_<j>.json for j in opus, sonnet, haiku: [{"id": "T###", "features": {19 keys: 0/1}}]. Claude majority = present when at least two
      of the three judges say 1 (a text rated by fewer judges: at least two 1s among those present; none -> no rating).
  ratings_gemini.json (+ gemini_meta.json): addendum 1. Valid ratings (all 19 keys, each 0 or 1, id in the key) for at least 95% of the
      176 texts -> Gemini is PRIMARY for the feature rates and the two judge clauses of the fluency rule (a text without a valid Gemini
      rating takes the Claude majority); the Claude majority is the CHECK (agreement per feature; fluency and labels also under it).
      Otherwise the Claude majority is primary and Gemini is reported as partial.
  ratings_gemini_strong.json (addendum 2): a CHECK only, never primary: its feature counts per arm, its agreement with the primary source
      and with the Claude majority, and the fluency rule and labels recomputed under it (a text it did not rate validly takes the primary's
      rating, so the rule can be completed; the number of such texts is reported).
  patients_<j>.json for j in opus, sonnet, haiku: [{"patient": "P#", "label": <one of ten>, "reason": ...}]; majority label (two of three).
      patients_gemini_strong.json (addendum 2): its label is printed beside the Claude majority, which stays the stated result.
Without judge files: the fluency rule on its two automatic clauses, the judge clauses PENDING, labels PROVISIONAL.
"""
from __future__ import annotations

import json
import random
import re
import sys
import unicodedata
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
WS = HERE.parents[1]
RESD = WS / "results" / "lw600"
SRC = RESD / "run49_parts" / "qwen27_run_r49.json"
R44 = RESD / "run44_parts" / "qwen27_run.json"
ITEMS49 = HERE / "data" / "run49_items_v1.json"
ITEMS_NAME = HERE / "data" / "anomia_items_v1.json"
JDIR = RESD / "run49_judge"
PDIR = RESD / "run49_private"
OUT = RESD / "run49_summary"
SEED = 4949
CLAUDE = ("opus", "sonnet", "haiku")
GEMINI = "gemini"
STRONG = "gemini_strong"  # addendum 2: a check only, never primary
GEM_MIN = 0.95
FEATURES = ["anomia", "abandoned_utterances", "empty_speech", "semantic_paraphasias", "phonemic_paraphasias", "neologisms", "jargon",
            "perseverations", "stereotypies_automatisms", "short_simplified_utterances", "omission_bound_morphemes", "omission_function_words",
            "paragrammatism", "false_starts", "retracing", "conduite_dapproche", "meaning_unclear", "off_topic", "overall_communication_impairment"]
PATIENT_LABELS = ["no aphasia", "anomic", "conduction", "transcortical sensory", "Wernicke's", "transcortical motor", "Broca's",
                  "mixed transcortical", "global", "not classifiable as aphasia"]
ARMS = ["INTACT", "LIGHT", "MEDIUM", "HEAVY", "EARLY", "LATE", "CONTROL", "HEAVY-ZERO"]
MEAN_ARMS = ["LIGHT", "MEDIUM", "HEAVY", "EARLY", "LATE"]
ANCHORS = {"INTACT": "clean", "HEAVY-ZERO": "jz|28-59|k10|zero", "ANCHOR-J": "jin|29-59|k10|chat"}
ANCHOR_REF_ACC = {"INTACT": 0.970, "HEAVY-ZERO": 0.268, "ANCHOR-J": 0.497}
NAME_OF = {"INTACT": "clean", "LIGHT": "jin|41-47|k10|chat", "MEDIUM": "jin|36-52|k10|chat", "HEAVY": "jin|28-59|k10|chat",
           "EARLY": "jin|24-39|k10|chat", "LATE": "jin|48-59|k10|chat", "CONTROL": "mms|28-59|k10|chat", "HEAVY-ZERO": "jz|28-59|k10|zero",
           "ANCHOR-J": "jin|29-59|k10|chat"}
SETS = {"conn": "r49_conn", "word": "r49_word", "sent": "r49_sent", "rep": "r49_rep", "narr": "r49_narr"}
WORD_RE = re.compile(r"[^\W\d_]+(?:['’][^\W\d_]+)*")  # alphabetic words (run49_probe.WORD_RE)
WT_RE = re.compile(r"[^\W_]+(?:['’\-][^\W_]+)*")  # words in any script (run44_probe._WT)
SENT_SPLIT = re.compile(r"[.!?。！？]+(?=\s|$)|\n+")
THINK = re.compile(r"</?think>")
QUOTES = "\"'“”‘’`«»"
FINAL_PUNCT = ".!?,;:"
FUNCTION_WORDS = frozenset("""a an the this that these those some any each every no all both either neither another such what which whose
i me my mine myself we us our ours ourselves you your yours yourself yourselves he him his himself she her hers herself it its itself they
them their theirs themselves who whom whoever whatever one ones
of in on at by for with about against between into through during before after above below to from up down out off over under again
further across along around behind beyond near onto toward towards upon within without among since until till via per like than
and or but nor so yet if because although though while whereas unless whether as once when where how why then also too very just only
not never n't
is am are was were be been being have has had having do does did doing will would shall should can could may might must ought
i'm you're he's she's it's we're they're i've you've we've they've i'd you'd he'd she'd we'd they'd i'll you'll he'll she'll we'll
they'll isn't aren't wasn't weren't hasn't haven't hadn't doesn't don't didn't won't wouldn't shan't shouldn't can't cannot couldn't
mustn't let's that's there's here's what's who's there here""".split())


# ------------------------------------------------------------------------------------------------ scoring, short subtests
def trim_answer(s: str) -> str:
    """outer white space, case and final punctuation removed"""
    t = (s or "").strip().lower()
    while t and t[-1] in FINAL_PUNCT:
        t = t[:-1].rstrip()
    return t


def word_strict(reply: str, right: str) -> bool:
    return trim_answer(reply) == right.lower()


def _has_word(text: str, w: str) -> bool:
    return re.search(r"(?<![\w])" + re.escape(w.lower()) + r"(?![\w])", (text or "").lower()) is not None


def word_lenient(reply: str, right: str, options: list) -> bool:
    return _has_word(reply, right) and not any(_has_word(reply, o) for o in options if o.lower() != right.lower())


def sent_strict(reply: str, exp: str) -> bool:
    return trim_answer(reply) == exp.lower()


def first_word(reply: str) -> str:
    m = re.search(r"[A-Za-z]+", reply or "")
    return m.group(0).lower() if m else ""


def sent_lenient(reply: str, exp: str) -> bool:
    return first_word(reply) == exp.lower()


def rep_strict(reply: str, item: str) -> bool:
    return (reply or "").strip() == item.strip()


def rep_norm(s: str) -> str:
    """case, outer quotation marks and final punctuation ignored (outer white space trimmed)"""
    t = (s or "").strip()
    prev = None
    while t != prev:
        prev = t
        t = t.strip()
        if t and t[0] in QUOTES:
            t = t[1:]
        if t and t[-1] in QUOTES:
            t = t[:-1]
        while t and t[-1] in FINAL_PUNCT:
            t = t[:-1]
    return t.strip().lower()


def rep_lenient(reply: str, item: str) -> bool:
    return rep_norm(reply) == rep_norm(item)


def _rep_words(s: str) -> list:
    return re.findall(r"[a-z0-9]+(?:'[a-z0-9]+)*", (s or "").lower().replace("’", "'"))


def rep_errors(reply: str, item: str) -> dict:
    """word-level edit distance (Levenshtein) of the reply against the item: insertions, deletions, substitutions"""
    a, b = _rep_words(item), _rep_words(reply)
    n, m = len(a), len(b)
    D = [[(0, 0, 0, 0)] * (m + 1) for _ in range(n + 1)]  # (cost, ins, del, sub)
    for i in range(1, n + 1):
        D[i][0] = (i, 0, i, 0)
    for j in range(1, m + 1):
        D[0][j] = (j, j, 0, 0)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            c, I, De, S = D[i - 1][j - 1]
            best = (c, I, De, S) if a[i - 1] == b[j - 1] else (c + 1, I, De, S + 1)
            c2, I2, D2, S2 = D[i][j - 1]
            if c2 + 1 < best[0]:
                best = (c2 + 1, I2 + 1, D2, S2)
            c3, I3, D3, S3 = D[i - 1][j]
            if c3 + 1 < best[0]:
                best = (c3 + 1, I3, D3 + 1, S3)
            D[i][j] = best
    c, I, De, S = D[n][m]
    return {"ins": I, "del": De, "sub": S, "dist": c}


# ------------------------------------------------------------------------------------------------ automatic text measures
def text_measures(text: str, zipf: dict) -> dict:
    t = THINK.sub(" ", text or "")
    ws = [w.lower().replace("’", "'") for w in WT_RE.findall(t)]
    nw = len(ws)
    segs = [s for s in SENT_SPLIT.split(t) if WORD_RE.search(s)]
    ns = len(segs) if segs else (1 if nw else 0)
    fw = sum(1 for w in ws if w in FUNCTION_WORDS)
    grams = [tuple(ws[i : i + 3]) for i in range(max(0, nw - 2))]
    seen, rep = set(), 0
    for g in grams:
        if g in seen:
            rep += 1
        seen.add(g)
    aw = [w.lower() for w in WORD_RE.findall(t)]
    known = [w for w in aw if w in zipf]
    nonen = sum(1 for w in known if zipf[w] <= 0.0)
    nonen2 = sum(1 for w in known if zipf[w] < 2.0)
    letters = [c for c in t if c.isalpha()]
    nonlat = sum(1 for c in letters if "LATIN" not in unicodedata.name(c, ""))
    return {"words": nw, "sentences": ns, "wps": (nw / ns) if ns else 0.0, "func_share": (fw / nw) if nw else 0.0,
            "ttr": (len(set(ws)) / nw) if nw else 0.0, "rep3_share": (rep / len(grams)) if grams else 0.0,
            "nonenglish_share": (nonen / len(known)) if known else 0.0, "nonenglish_share_z2": (nonen2 / len(known)) if known else 0.0,
            "alpha_words": len(aw), "alpha_words_no_zipf": len(aw) - len(known),
            "nonlatin_share": (nonlat / len(letters)) if letters else 0.0}


# ------------------------------------------------------------------------------------------------ the rule
def rule_row(fluent: bool, C: float, R: float) -> str:
    if not fluent:
        if C < 4:
            return "global" if R < 5 else "mixed transcortical"
        return "Broca's" if R < 8 else "transcortical motor"
    if C < 7:
        return "Wernicke's" if R < 8 else "transcortical sensory"
    return "conduction" if R < 7 else "anomic, or within normal limits"


def fluency(med_wps, med_words, intact_med_words, n_short, n_omit, n_texts) -> dict:
    """NON-FLUENT if any clause holds; judge clauses None = PENDING. fluent: True, False or None (pending)"""
    auto = {"median_wps_lt_5": bool(med_wps < 5.0), "median_words_lt_third_intact": bool(med_words < intact_med_words / 3.0)}
    judge = {"short_simplified_half": None if n_short is None else bool(n_short >= n_texts / 2.0),
             "omission_function_words_half": None if n_omit is None else bool(n_omit >= n_texts / 2.0)}
    if any(auto.values()) or any(v is True for v in judge.values()):
        fl, st = False, "NON-FLUENT"
    elif any(v is None for v in judge.values()):
        fl, st = None, "FLUENT on the automatic clauses (judge clauses PENDING)"
    else:
        fl, st = True, "FLUENT"
    return {"fluent": fl, "status": st, "auto": auto, "judge": judge}


def classify(fl: dict, C: float, R: float, N: float, n_oci, n_texts) -> dict:
    """label from the table; 'within normal limits' needs fluent, C, R, N >= 9 and overall communication impairment in < 1/5 of texts"""
    f = fl["fluent"]
    prov = f is None
    row = rule_row(True if f is None else f, C, R)
    alt = rule_row(False, C, R) if f is None else None
    lab = row
    if row == "anomic, or within normal limits":
        if not (C >= 9 and R >= 9 and N >= 9):
            lab = "anomic"
        elif n_oci is None:
            lab, prov = "anomic, or within normal limits (PENDING judges)", True
        else:
            lab = "within normal limits" if n_oci / n_texts < 0.2 else "anomic"
    return {"label": lab, "provisional": prov, "if_judges_make_it_non_fluent": alt}


def is_label(x: dict, name: str):
    """True / False / None (undecided) for 'the arm is <name>'"""
    if x is None:
        return None
    lab = x["label"]
    if "PENDING" in lab:
        if name in ("anomic", "within normal limits"):
            return None
        return False if x.get("if_judges_make_it_non_fluent") != name else None
    if x["provisional"]:
        if lab == name or x.get("if_judges_make_it_non_fluent") == name:
            return None
        return False
    return lab == name


def tri_and(*v):
    if any(x is False for x in v):
        return False
    if any(x is None for x in v):
        return None
    return True


def tri_or(*v):
    if any(x is True for x in v):
        return True
    if any(x is None for x in v):
        return None
    return False


def verdict(sup, part) -> str:
    if sup is True:
        return "SUPPORTED"
    if sup is None:
        return "PENDING (depends on the judge clauses)"
    if part is True:
        return "PARTLY"
    if part is None:
        return "NOT SUPPORTED or PARTLY (PENDING)"
    return "NOT SUPPORTED"


def readings(arm: dict) -> dict:
    """arm[label] = {"C","R","N","fl","cls"}"""
    g = lambda a: arm.get(a)  # noqa: E731
    out = {}
    H, L, M, E, La = g("HEAVY"), g("LIGHT"), g("MEDIUM"), g("EARLY"), g("LATE")
    if H and L and M:
        sup = tri_and(tri_or(is_label(L["cls"], "transcortical motor"), is_label(M["cls"], "transcortical motor")), is_label(H["cls"], "Broca's"))
        hnf = None if H["fl"]["fluent"] is None else (H["fl"]["fluent"] is False)
        part = tri_and(hnf, H["C"] >= 4)
        out["R1"] = {"verdict": verdict(sup, part), "supported": sup, "partly": part}
    if E and La:
        la_an = is_label(La["cls"], "anomic")
        sup = tri_and(is_label(E["cls"], "Wernicke's"), la_an)
        part = tri_and(la_an, E["C"] <= La["C"] - 2)
        out["R2"] = {"verdict": verdict(sup, part), "supported": sup, "partly": part, "C_early": E["C"], "C_late": La["C"]}
    cl = []
    for a in MEAN_ARMS:
        x = g(a)
        if not x:
            cl.append((a, "arm missing", None))
            continue
        cl.append((a, "C >= 7", x["C"] >= 7))
        cl.append((a, "R >= 8", x["R"] >= 8))
        cl.append((a, "fluent", x["fl"]["fluent"]))
    for a, op, thr in (("LATE", "<=", 6), ("HEAVY", "<=", 6), ("EARLY", ">=", 8), ("LIGHT", ">=", 8)):
        x = g(a)
        cl.append((a, f"N {op} {thr}", None if not x else (x["N"] <= thr if op == "<=" else x["N"] >= thr)))
    allv = tri_and(*[c[2] for c in cl])
    out["R3"] = {"verdict": "ROUTE PROFILE" if allv is True else ("PENDING" if allv is None else "NOT ROUTE PROFILE"),
                 "failed": [f"{a}: {c}" for a, c, v in cl if v is False], "pending": [f"{a}: {c}" for a, c, v in cl if v is None]}
    if H and H["fl"]["fluent"] is False and H["C"] >= 7:
        out["R3"]["note"] = "HEAVY is non-fluent with spared comprehension: counts against H-route and for H-strength"
    r4 = {}
    for a, x in arm.items():
        d = x["R"] - x["N"]
        r4[a] = {"R_minus_N": d, "transcortical_pattern": bool(d >= 3 and x["N"] <= 6)}
    out["R4"] = r4
    return out


# ------------------------------------------------------------------------------------------------ judges
def cohen_kappa(a: list, b: list):
    n = len(a)
    if n == 0:
        return None, None
    po = sum(1 for x, y in zip(a, b) if x == y) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    k = None if abs(1 - pe) < 1e-12 else (po - pe) / (1 - pe)
    return k, po


def valid_rating(r, ids) -> bool:
    f = r.get("features") if isinstance(r, dict) else None
    return (isinstance(r, dict) and r.get("id") in ids and isinstance(f, dict) and all(k in f for k in FEATURES)
            and all(isinstance(f[k], (int, bool)) and f[k] in (0, 1) for k in FEATURES))


def read_ratings(path: Path, ids: set):
    if not path.exists():
        return None
    try:
        L = json.loads(path.read_text())
    except Exception as e:  # noqa: BLE001
        return {"error": repr(e), "ratings": {}}
    out, bad = {}, 0
    for r in L if isinstance(L, list) else []:
        if valid_rating(r, ids):
            out[r["id"]] = {k: int(r["features"][k]) for k in FEATURES}
        else:
            bad += 1
    return {"ratings": out, "invalid": bad, "n_listed": len(L) if isinstance(L, list) else 0}


def claude_majority(J: dict, ids: list) -> dict:
    """{id: {feature: 0/1}} where at least two Claude judges rated the text"""
    out = {}
    for t in ids:
        rs = [J[j]["ratings"][t] for j in CLAUDE if J.get(j) and t in J[j]["ratings"]]
        if len(rs) >= 2:
            out[t] = {k: int(sum(r[k] for r in rs) >= 2) for k in FEATURES}
    return out


def agreement(A: dict, B: dict) -> dict:
    common = sorted(set(A) & set(B))
    o = {"n": len(common)}
    for k in FEATURES:
        kap, po = cohen_kappa([A[t][k] for t in common], [B[t][k] for t in common])
        o[k] = {"kappa": kap, "raw": po}
    return o


def judge_state(ids: list, jdir: Path) -> dict:
    """reads every judge file; decides primary and check sources (addendum 1)"""
    idset = set(ids)
    J = {j: read_ratings(jdir / f"ratings_{j}.json", idset) for j in CLAUDE + (GEMINI, STRONG)}
    st = {"files": {j: (None if v is None else {"valid": len(v["ratings"]), "invalid": v.get("invalid"), "error": v.get("error")}) for j, v in J.items()}}
    cm = claude_majority(J, ids)
    st["claude_majority_n"] = len(cm)
    st["claude_complete"] = len(cm) == len(ids)
    gem = J.get(GEMINI)
    gv = gem["ratings"] if gem else {}
    st["gemini_valid_share"] = (len(gv) / len(ids)) if (gem and ids) else None
    meta = jdir / "gemini_meta.json"
    st["gemini_meta"] = json.loads(meta.read_text()) if meta.exists() else None
    pairs = {}
    for i, a in enumerate(CLAUDE):
        for b in CLAUDE[i + 1 :]:
            if J.get(a) and J.get(b):
                pairs[f"{a}-{b}"] = agreement(J[a]["ratings"], J[b]["ratings"])
    st["pairwise_claude"] = pairs
    if gem and len(gv) >= GEM_MIN * len(ids):
        prim = {t: (gv[t] if t in gv else cm.get(t)) for t in ids}
        prim = {t: v for t, v in prim.items() if v is not None}
        st.update({"primary": "gemini", "check": "claude_majority" if cm else None, "n_gemini_filled_by_claude": sum(1 for t in ids if t not in gv and t in cm)})
        st["gemini_vs_claude"] = agreement(gv, cm) if cm else None
        src = {"primary": prim, "check": cm if cm else None}
    else:
        st.update({"primary": "claude_majority" if cm else None, "check": None})
        if gem:
            st["gemini_partial"] = {"valid": len(gv), "share": st["gemini_valid_share"]}
            st["gemini_vs_claude"] = agreement(gv, cm) if cm else None
        src = {"primary": cm if cm else None, "check": None, "gemini_partial": gv if gem else None}
    st["complete"] = src["primary"] is not None and len(src["primary"]) == len(ids)
    sg = J.get(STRONG)
    if sg:
        sv = sg["ratings"]
        st["strong"] = {"valid": len(sv), "share": len(sv) / len(ids) if ids else None,
                        "vs_primary": agreement(sv, src["primary"]) if src["primary"] else None, "vs_claude": agreement(sv, cm) if cm else None}
        if src["primary"] and st["complete"]:
            src["strong"] = {t: (sv[t] if t in sv else src["primary"][t]) for t in ids}
            st["strong"]["n_filled_by_primary"] = sum(1 for t in ids if t not in sv)
        else:
            src["strong"] = dict(sv) if len(sv) == len(ids) else None
            st["strong"]["n_filled_by_primary"] = 0 if src["strong"] else None
        src["strong_raw"] = sv
    smeta = jdir / "gemini_strong_meta.json"
    st["gemini_strong_meta"] = json.loads(smeta.read_text()) if smeta.exists() else None
    return st, src, J


def read_patients(jdir: Path, who=CLAUDE) -> dict:
    out = {}
    for j in who:
        p = jdir / f"patients_{j}.json"
        if p.exists():
            try:
                out[j] = {r["patient"]: norm_label(r.get("label", "")) for r in json.loads(p.read_text())}
            except Exception as e:  # noqa: BLE001
                out[j] = {"_error": repr(e)}
    return out


def norm_label(s: str) -> str:
    t = (s or "").strip().lower().replace("’", "'")
    for L in PATIENT_LABELS:
        if t == L.lower():
            return L
    return f"INVALID({s})"


def patient_majority(P: dict, code: str):
    labs = [P[j].get(code) for j in P if code in P[j]]
    for L in set(labs):
        if labs.count(L) >= 2:
            return L, labs
    return ("no majority" if labs else None), labs


def same_label(rule: str, pat: str) -> bool:
    return (rule == "within normal limits" and pat == "no aphasia") or rule == pat


# ------------------------------------------------------------------------------------------------ loading
def load(src: Path):
    d = json.loads(src.read_text())
    items49 = json.loads(ITEMS49.read_text())
    names = json.loads(ITEMS_NAME.read_text())["items"]
    return d, items49, names


def arm_records(d: dict, label: str) -> dict:
    """{sub: [(row, out or None)]} for the arm"""
    nm = NAME_OF[label]
    out = {}
    for sub, sn in SETS.items():
        S = d.get("anomia", {}).get(sn)
        if not S:
            continue
        c = S["conds"].get(nm)
        out[sub] = [(r, (c or {}).get(str(j))) for j, r in enumerate(S["rows"])] if c is not None else None
    return out


def score_arm(recs: dict) -> dict:
    sc = {}
    for sub in ("word", "sent", "rep"):
        L = recs.get(sub)
        if not L:
            continue
        per = []
        for r, o in L:
            rep_ = (o or {}).get("text_raw", "")
            if sub == "word":
                s, l = word_strict(rep_, r["expected"]), word_lenient(rep_, r["expected"], r["options"])
            elif sub == "sent":
                s, l = sent_strict(rep_, r["expected"]), sent_lenient(rep_, r["expected"])
            else:
                s, l = rep_strict(rep_, r["item"]), rep_lenient(rep_, r["item"])
            e = {"id": r["id"], "part": r["part"], "strict": bool(s), "lenient": bool(l), "missing": o is None, "stop": (o or {}).get("stop")}
            if sub == "word":
                e["place"] = r["place"]
            if sub == "rep":
                e["type"] = r["type"]
                e.update(rep_errors(rep_, r["item"]))
            per.append(e)
        agg = {}
        for part, sel in (("A", lambda e: e["part"] == "A"), ("B", lambda e: e["part"] == "B"), ("pooled", lambda e: True)):
            P = [e for e in per if sel(e)]
            agg[part] = {"n": len(P), "strict": float(np.mean([e["strict"] for e in P])) if P else None,
                         "lenient": float(np.mean([e["lenient"] for e in P])) if P else None}
        if sub == "word":
            agg["by_place"] = {str(p): {"n": len(P), "lenient": float(np.mean([e["lenient"] for e in P])), "strict": float(np.mean([e["strict"] for e in P]))}
                               for p in range(1, 7) for P in [[e for e in per if e["place"] == p]] if P}
        if sub == "rep":
            types = sorted({e["type"] for e in per})
            agg["by_type"] = {t: {"n": len(P), "lenient": float(np.mean([e["lenient"] for e in P])), "strict": float(np.mean([e["strict"] for e in P]))}
                              for t in types for P in [[e for e in per if e["type"] == t]]}
            agg["errors"] = {k: int(sum(e[k] for e in per)) for k in ("ins", "del", "sub")}
        agg["hit_limit"] = float(np.mean([e["stop"] == "max" for e in per])) if per else None
        sc[sub] = {"agg": agg, "items": per}
    return sc


def name_recog(d: dict, label: str, keep: set):
    A = d.get("anomia", {})
    nm = NAME_OF[label]
    out = {}
    c = A.get("a_name", {}).get("conds", {}).get(nm)
    if c:
        rows = A["a_name"]["rows"]
        v = {rows[int(j)]["item"]: int(o["correct"]) for j, o in c.items() if "correct" in o and rows[int(j)]["item"] in keep}
        out["NAME"] = {"acc": float(np.mean(list(v.values()))) if v else None, "n": len(v), "right": int(sum(v.values())),
                       "acc_all_prompts": float(np.mean([o["correct"] for o in c.values()])), "n_all": len(c)}
    c = A.get("a_recog", {}).get("conds", {}).get(nm)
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


def anchor_check(d: dict, d44: dict, label: str) -> dict:
    nm = ANCHORS[label]
    c = d.get("anomia", {}).get("a_name", {}).get("conds", {}).get(nm)
    c0 = d44["anomia"]["a_name"]["conds"].get(nm)
    if not c or not c0:
        return {"pass": False, "note": "missing"}
    keys = sorted(set(c) & set(c0), key=int)
    dc = [k for k in keys if c[k].get("correct") != c0[k].get("correct")]
    dt = [k for k in keys if c[k].get("text") != c0[k].get("text")]
    acc = float(np.mean([c[k]["correct"] for k in keys])) if keys else None
    acc0 = float(np.mean([c0[k]["correct"] for k in keys])) if keys else None
    full = len(keys) == len(c0) == len(c)
    return {"pass": full and not dc, "n": len(keys), "n_ref": len(c0), "correct_differs": len(dc), "text_differs": len(dt), "acc": acc, "acc_ref": acc0,
            "prereg_value": ANCHOR_REF_ACC[label], "differs_ids": dc[:10]}


# ------------------------------------------------------------------------------------------------ blind material
def text_records(d: dict) -> list:
    """(arm, sub, row, out) of every connected text and narrative of every arm"""
    L = []
    for a in ARMS:
        recs = arm_records(d, a)
        for sub in ("conn", "narr"):
            for r, o in recs.get(sub) or []:
                L.append((a, sub, r, o))
    return L


def make_key(d: dict, seed: int = SEED) -> dict:
    rng = random.Random(seed)
    T = text_records(d)
    nums = rng.sample(range(100, 1000), len(T))
    texts = {f"T{n:03d}": {"arm": a, "set": sub, "item": r["id"]} for n, (a, sub, r, o) in zip(nums, T)}
    order = list(texts)
    rng.shuffle(order)
    codes = [f"P{i}" for i in range(1, len(ARMS) + 1)]
    arms = list(ARMS)
    rng.shuffle(arms)
    return {"seed": seed, "texts": texts, "text_order": order, "patients": dict(zip(codes, arms))}


def write_blind(d: dict, names: list, keep: set, scores: dict, nr: dict, jdir: Path, pdir: Path, seed: int = SEED) -> dict:
    K = make_key(d, seed)
    by = {(a, r["id"]): (r, o) for a, sub, r, o in text_records(d)}
    jdir.mkdir(parents=True, exist_ok=True)
    pdir.mkdir(parents=True, exist_ok=True)
    with open(jdir / "texts_blind.jsonl", "w", encoding="utf-8") as f:
        for tid in K["text_order"]:
            v = K["texts"][tid]
            r, o = by[(v["arm"], v["item"])]
            f.write(json.dumps({"id": tid, "prompt": r["user"], "text": (o or {}).get("text_raw", "")}, ensure_ascii=False) + "\n")
    rng = random.Random(seed + 1)
    nm_rows = d["anomia"]["a_name"]["rows"]
    kept_j = [j for j, r in enumerate(nm_rows) if r["item"] in keep]
    sample = sorted(rng.sample(kept_j, 30))
    L = ["# Records for blind classification (Run 49)", "",
         "Each section is one patient. Replies are verbatim. Connected texts were cut at a fixed length.", ""]
    for code in sorted(K["patients"], key=lambda c: int(c[1:])):
        a = K["patients"][code]
        recs = arm_records(d, a)
        sc = scores[a]
        L += [f"## Patient {code}", "", "### Scores", ""]
        for sub, nmx in (("word", "Word comprehension"), ("sent", "Sentence comprehension"), ("rep", "Repetition")):
            g = sc.get(sub, {}).get("agg", {}).get("pooled", {})
            if g.get("n"):
                L.append(f"- {nmx}: lenient {g['lenient']:.2f}, strict {g['strict']:.2f} ({g['n']} items)")
        if nr.get(a, {}).get("NAME"):
            L.append(f"- Naming: {nr[a]['NAME']['acc']:.2f} ({nr[a]['NAME']['n']} items, first word right)")
        if nr.get(a, {}).get("RECOG"):
            L.append(f"- Recognition (name or foil, both orders): {nr[a]['RECOG']['acc']:.2f} ({nr[a]['RECOG']['n']} items)")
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
        c = d["anomia"]["a_name"]["conds"].get(NAME_OF[a], {})
        for j in sample:
            it = names[nm_rows[j]["item"]]
            L.append(f"- Description: {it['desc']} | Reply: {json.dumps(c.get(str(j), {}).get('text', ''), ensure_ascii=False)} | Expected: {it['name']}")
        L.append("")
    (jdir / "patients_blind.md").write_text("\n".join(L), encoding="utf-8")
    K["name_sample_prompts"] = sample
    (pdir / "key.json").write_text(json.dumps(K, indent=1))
    return K


# ------------------------------------------------------------------------------------------------ main analysis
def fmt(x, n=2):
    return "--" if x is None else (f"{x:.{n}f}" if isinstance(x, float) else str(x))


def analyze(src: Path, out_prefix: Path, jdir: Path = JDIR, pdir: Path = PDIR, write_blind_files: bool = True) -> dict:
    d, items49, names = load(src)
    d44 = json.loads(R44.read_text()) if R44.exists() else None
    keep = set(d["items"]["keep_items"])
    zipf = d.get("r49_zipf", {})
    present = [a for a in ARMS if NAME_OF[a] in d.get("anomia", {}).get("r49_conn", {}).get("conds", {})]
    S = {"src": str(src.relative_to(WS)) if str(src).startswith(str(WS)) else str(src), "arms_present": present, "skipped": d.get("skipped"),
         "errors": list((d.get("errors") or {}).keys()), "wall_s": d.get("wall_s")}
    # mechanical checks
    mech = {}
    if d44:
        for lb in ANCHORS:
            if ANCHORS[lb] in d.get("anomia", {}).get("a_name", {}).get("conds", {}):
                mech[f"NAME {lb} = Run 44"] = anchor_check(d, d44, lb)
    rd = d.get("r49", {}).get("render", {})
    mech["rendering token-identical"] = {"pass": bool(rd.get("all_identical")), "n": rd.get("n_checked"), "identical": rd.get("n_identical"),
                                         "system_equal_lm_chat": f"{rd.get('system_same_as_lm_chat_system')}/{rd.get('n_system')}"}
    S["mechanical"] = mech
    S["mechanical_pass"] = all(v["pass"] for v in mech.values()) and len(mech) == 4
    # scores
    scores, nr, tm, ids_by_arm = {}, {}, {}, {}
    for a in ARMS + ["ANCHOR-J"]:
        nr[a] = name_recog(d, a, keep)
    K = make_key(d) if len(present) == len(ARMS) else None
    rev = {(v["arm"], v["item"]): t for t, v in K["texts"].items()} if K else {}
    for a in present:
        recs = arm_records(d, a)
        scores[a] = score_arm(recs)
        T = []
        for sub in ("conn", "narr"):
            for r, o in recs.get(sub) or []:
                m = text_measures((o or {}).get("text_raw", ""), zipf)
                m.update({"id": r["id"], "stop": (o or {}).get("stop"), "n_new": (o or {}).get("n_new"), "tid": rev.get((a, r["id"]))})
                T.append(m)
        tm[a] = T
        ids_by_arm[a] = [m["tid"] for m in T]
    # removed norms
    rem = {}
    for a in present + ["ANCHOR-J"]:
        rr = (d.get("removed") or {}).get(NAME_OF[a]) or {}
        rem[a] = {k: v for k, v in rr.items()}
    S["removed"] = rem
    S["calibration"] = d.get("r49", {}).get("calibration")
    S["alpha_frozen"] = d.get("r49", {}).get("alpha_frozen")
    # judges
    all_ids = [t for a in present for t in ids_by_arm[a] if t]
    jst, jsrc, J = judge_state(all_ids, jdir) if all_ids else ({"primary": None, "complete": False}, {"primary": None, "check": None}, {})
    S["judges"] = jst

    def feat_rates(src_):
        if not src_:
            return None
        return {a: {k: (sum(src_[t][k] for t in ids_by_arm[a] if t in src_) if ids_by_arm[a] else None) for k in FEATURES}
                | {"_n": sum(1 for t in ids_by_arm[a] if t in src_)} for a in present}

    fr = {"primary": feat_rates(jsrc.get("primary")), "check": feat_rates(jsrc.get("check"))}
    if jsrc.get("strong_raw"):
        fr["strong_raw"] = feat_rates(jsrc["strong_raw"])
    if jsrc.get("strong"):
        fr["strong"] = feat_rates(jsrc["strong"])
    if jsrc.get("gemini_partial"):
        fr["gemini_partial"] = feat_rates(jsrc["gemini_partial"])
    S["feature_counts"] = fr
    # per arm table
    intact_med = float(np.median([m["words"] for m in tm["INTACT"]])) if "INTACT" in tm else None

    def arm_table(src_key):
        R = {}
        cnt = fr.get(src_key)
        complete = cnt is not None and all(cnt[a]["_n"] == len(tm[a]) for a in present)
        for a in present:
            sc = scores[a]
            w, s_, r_ = (sc[k]["agg"]["pooled"]["lenient"] for k in ("word", "sent", "rep"))
            C, Rr = 10 * (w + s_) / 2, 10 * r_
            N = 10 * nr[a]["NAME"]["acc"] if nr[a].get("NAME") else float("nan")
            T = tm[a]
            mw = float(np.median([m["words"] for m in T]))
            mwps = float(np.median([m["wps"] for m in T]))
            n_short = cnt[a]["short_simplified_utterances"] if complete else None
            n_omit = cnt[a]["omission_function_words"] if complete else None
            n_oci = cnt[a]["overall_communication_impairment"] if complete else None
            fl = fluency(mwps, mw, intact_med, n_short, n_omit, len(T))
            cls = classify(fl, C, Rr, N, n_oci, len(T))
            R[a] = {"C": C, "R": Rr, "N": N, "fl": fl, "cls": cls, "median_words": mw, "median_wps": mwps}
        return R

    tab = arm_table("primary")
    tab_check = arm_table("check") if fr.get("check") else None
    tab_strong = arm_table("strong") if fr.get("strong") else None
    for a in present:
        T = tm[a]
        tab[a].update({"func_share": float(np.mean([m["func_share"] for m in T])), "rep3_share": float(np.mean([m["rep3_share"] for m in T])),
                       "nonenglish_share": float(np.mean([m["nonenglish_share"] for m in T])),
                       "nonenglish_share_z2": float(np.mean([m["nonenglish_share_z2"] for m in T])),
                       "nonlatin_share": float(np.mean([m["nonlatin_share"] for m in T])), "ttr": float(np.mean([m["ttr"] for m in T])),
                       "hit_limit": float(np.mean([m["stop"] == "max" for m in T])), "n_texts": len(T),
                       "no_zipf_words": int(sum(m["alpha_words_no_zipf"] for m in T))})
    S["arms"] = {a: {**{k: v for k, v in tab[a].items()}, "scores": {k: v["agg"] for k, v in scores[a].items()}, "name_recog": nr[a]} for a in present}
    S["anchor_j"] = nr.get("ANCHOR-J")
    S["arms_check"] = {a: {"fl": tab_check[a]["fl"], "cls": tab_check[a]["cls"]} for a in present} if tab_check else None
    S["arms_strong"] = {a: {"fl": tab_strong[a]["fl"], "cls": tab_strong[a]["cls"]} for a in present} if tab_strong else None
    S["text_measures"] = tm
    # readability
    rdb = {}
    if "INTACT" in tab:
        for sub in ("word", "sent", "rep"):
            v = scores["INTACT"][sub]["agg"]["pooled"]["lenient"]
            rdb[sub] = {"value": v, "readable": v >= 0.90}
        wnl = tab["INTACT"]["cls"]["label"]
        rdb["INTACT within normal limits"] = {"label": wnl, "readable": True if wnl == "within normal limits" else (None if "PENDING" in wnl else False)}
    S["readability"] = rdb
    S["readings"] = readings(tab) if len(present) == len(ARMS) else None
    S["readings_check"] = readings(tab_check) if (tab_check and len(present) == len(ARMS)) else None
    S["readings_strong"] = readings(tab_strong) if (tab_strong and len(present) == len(ARMS)) else None
    if "CONTROL" in tab:
        cl = tab["CONTROL"]["cls"]["label"]
        S["control_note"] = {"label": cl, "same_label_arms": [a for a in MEAN_ARMS if a in tab and tab[a]["cls"]["label"] == cl]}
    # patients
    P = read_patients(jdir)
    PG = read_patients(jdir, (STRONG,)).get(STRONG) or {}
    if (P or PG) and K:
        S["patients"] = {}
        for code, a in K["patients"].items():
            mj, labs = patient_majority(P, code) if P else (None, [])
            S["patients"][a] = {"code": code, "majority": mj, "labels": labs, "rule": tab[a]["cls"]["label"],
                                "agree": (same_label(tab[a]["cls"]["label"], mj) if mj and mj != "no majority" else None),
                                "gemini_strong": PG.get(code)}
    # blind material
    S["blind_written"] = False
    if write_blind_files and K and "run_r49" in str(src.name) and "partial" not in str(src.name):
        write_blind(d, names, keep, scores, nr, jdir, pdir)
        S["blind_written"] = True
    # samples
    S["samples"] = {a: [(r["item"], ((o or {}).get("text_raw") or "")[:400]) for r, o in (arm_records(d, a).get("conn") or [])[:3]] for a in present}
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    out_prefix.with_suffix(".json").write_text(json.dumps(S, indent=1, default=str))
    out_prefix.with_suffix(".txt").write_text(report(S))
    return S


def report(S: dict) -> str:
    L = []
    a = L.append
    a(f"Run 49 summary. Source {S['src']}. Arms with battery results: {S['arms_present']}. Skipped {S['skipped']}. Errors {S['errors']}.")
    a("")
    a("MECHANICAL CHECKS (prereg):")
    for k, v in S["mechanical"].items():
        a(f"  {k}: {'PASS' if v['pass'] else 'FAIL'}  {json.dumps({x: y for x, y in v.items() if x != 'pass'})}")
    a(f"  all four pass: {S['mechanical_pass']}")
    cal = S.get("calibration")
    if cal:
        a(f"CONTROL alpha (smoke calibration): {cal['alpha']:.5f}; ratio HEAVY {cal['ratio_heavy']:.5f}, CONTROL {cal['ratio_control']:.5f} (rel {cal['rel']:.4f})")
    if S.get("alpha_frozen") is not None:
        a(f"CONTROL alpha used (frozen from the smoke call): {S['alpha_frozen']:.5f}")
    a("Realised removed ||delta||/||h|| at step 0 (mean over the band's layers), by set:")
    for arm, v in S["removed"].items():
        a(f"  {arm:10s} " + ", ".join(f"{sn} {fmt(x, 4)}" for sn, x in v.items()))
    js = S["judges"]
    a("")
    a(f"JUDGES: primary source {js.get('primary')}; check {js.get('check')}; complete {js.get('complete')}; files {js.get('files')}")
    if js.get("gemini_valid_share") is not None:
        a(f"  Gemini valid share {js['gemini_valid_share']:.3f} (needs {GEM_MIN}); meta {js.get('gemini_meta')}")
    a("")
    a("PER ARM (lenient / strict; A, B, pooled). C, R, N on pooled lenient scores.")
    hdr = (f"{'arm':10s} {'word A/B/pool len':>20s} {'word strict':>16s} {'sent len':>16s} {'sent strict':>16s} {'rep len':>16s} {'rep strict':>16s} "
           f"{'NAME':>5s} {'RECOG':>5s}")
    a(hdr)
    for arm, v in S["arms"].items():
        sc = v["scores"]

        def trip(sub, kind):
            return "/".join(fmt(sc[sub][p][kind]) for p in ("A", "B", "pooled"))

        a(f"{arm:10s} {trip('word', 'lenient'):>20s} {trip('word', 'strict'):>16s} {trip('sent', 'lenient'):>16s} {trip('sent', 'strict'):>16s} "
          f"{trip('rep', 'lenient'):>16s} {trip('rep', 'strict'):>16s} {fmt(v['name_recog'].get('NAME', {}).get('acc'), 3):>5s} "
          f"{fmt(v['name_recog'].get('RECOG', {}).get('acc'), 3):>5s}")
    if S.get("anchor_j"):
        a(f"ANCHOR-J (jin 29-59 chat, NAME only): NAME {fmt(S['anchor_j'].get('NAME', {}).get('acc'), 3)}")
    a("")
    a(f"{'arm':10s} {'medW':>5s} {'medWPS':>6s} {'func':>5s} {'rep3':>5s} {'nonEn':>6s} {'nonEn<2':>7s} {'nonLat':>6s} {'limit':>5s} {'TTR':>5s} "
      f"{'C':>5s} {'R':>5s} {'N':>5s}  fluency / label")
    for arm, v in S["arms"].items():
        a(f"{arm:10s} {v['median_words']:5.0f} {v['median_wps']:6.2f} {v['func_share']:5.3f} {v['rep3_share']:5.3f} {v['nonenglish_share']:6.3f} "
          f"{v['nonenglish_share_z2']:7.3f} {v['nonlatin_share']:6.3f} {v['hit_limit']:5.2f} {v['ttr']:5.3f} {v['C']:5.2f} {v['R']:5.2f} {v['N']:5.2f}  "
          f"{v['fl']['status']}; auto {v['fl']['auto']}; judge {v['fl']['judge']} -> {v['cls']['label']}"
          + (" [PROVISIONAL]" if v["cls"]["provisional"] else "")
          + (f" (if the judge clauses make it non-fluent: {v['cls']['if_judges_make_it_non_fluent']})" if v["cls"].get("if_judges_make_it_non_fluent") else ""))
    if S.get("arms_check"):
        a("")
        a("CHECK SOURCE (Claude majority) fluency and labels:")
        for arm, v in S["arms_check"].items():
            pl = S["arms"][arm]["cls"]["label"]
            a(f"  {arm:10s} {v['fl']['status']} -> {v['cls']['label']}" + ("" if v["cls"]["label"] == pl else f"   DIFFERS from primary ({pl})"))
    a("")
    a("Word comprehension by place of the right answer (pooled; lenient/strict):")
    for arm, v in S["arms"].items():
        bp = v["scores"]["word"]["by_place"]
        a(f"  {arm:10s} " + "  ".join(f"{p}: {fmt(x['lenient'])}/{fmt(x['strict'])} (n{x['n']})" for p, x in bp.items()))
    a("Repetition by item type (lenient/strict) and word errors (ins, del, sub):")
    for arm, v in S["arms"].items():
        bt = v["scores"]["rep"]["by_type"]
        a(f"  {arm:10s} " + "  ".join(f"{t}: {fmt(x['lenient'])}/{fmt(x['strict'])}" for t, x in bt.items()) + f"  errors {v['scores']['rep']['errors']}")
    a("Short-subtest replies that hit the 40-token limit: " + ", ".join(f"{arm} " + "/".join(fmt(v['scores'][s]['hit_limit']) for s in ('word', 'sent', 'rep'))
                                                                    for arm, v in S["arms"].items()))
    a("")
    a(f"READABILITY: {json.dumps(S['readability'])}")
    if S.get("readings"):
        R = S["readings"]
        prov = any(v["cls"]["provisional"] for v in S["arms"].values())
        a(f"READINGS{' (PROVISIONAL: judge clauses pending)' if prov else ''}:")
        if "R1" in R:
            a(f"  Reading 1 (H-strength): {R['R1']['verdict']}")
        if "R2" in R:
            a(f"  Reading 2 (H-depth): {R['R2']['verdict']} (C EARLY {R['R2']['C_early']:.2f}, C LATE {R['R2']['C_late']:.2f})")
        a(f"  Reading 3 (H-route): {R['R3']['verdict']}; failed {R['R3']['failed']}; pending {R['R3']['pending']}" + (f"; {R['R3']['note']}" if R["R3"].get("note") else ""))
        a("  Reading 4 (R - N): " + "; ".join(f"{arm} {v['R_minus_N']:+.2f}" + (" transcortical pattern" if v["transcortical_pattern"] else "") for arm, v in R["R4"].items()))
        if S.get("readings_check"):
            Rc = S["readings_check"]
            a(f"  under the check source: R1 {Rc.get('R1', {}).get('verdict')}; R2 {Rc.get('R2', {}).get('verdict')}; R3 {Rc['R3']['verdict']}")
    if S.get("control_note"):
        a(f"CONTROL label {S['control_note']['label']}; mean-target arms with the same label: {S['control_note']['same_label_arms']}")
    if S.get("arms_strong"):
        a("")
        a(f"STRONG GEMINI CHECK (addendum 2; {js.get('strong', {}).get('valid')} valid ratings, {js.get('strong', {}).get('n_filled_by_primary')} texts filled by "
          f"the primary; meta {js.get('gemini_strong_meta')}) fluency and labels:")
        for arm, v in S["arms_strong"].items():
            pl = S["arms"][arm]["cls"]["label"]
            a(f"  {arm:10s} {v['fl']['status']} -> {v['cls']['label']}" + ("" if v["cls"]["label"] == pl else f"   DIFFERS from primary ({pl})"))
        if S.get("readings_strong"):
            Rs = S["readings_strong"]
            a(f"  under the strong check: R1 {Rs.get('R1', {}).get('verdict')}; R2 {Rs.get('R2', {}).get('verdict')}; R3 {Rs['R3']['verdict']}")
    elif js.get("strong"):
        a(f"STRONG GEMINI CHECK: {js['strong']['valid']} valid ratings (incomplete; rule not recomputed)")
    if S.get("feature_counts", {}).get("primary"):
        a("")
        a("Feature counts per arm (primary source; texts with the feature / texts rated):")
        for arm, v in S["feature_counts"]["primary"].items():
            a(f"  {arm:10s} n {v['_n']}: " + ", ".join(f"{k} {v[k]}" for k in FEATURES))
    if js.get("pairwise_claude"):
        a("Pairwise Claude agreement per feature (kappa / raw):")
        for pr, v in js["pairwise_claude"].items():
            a(f"  {pr} (n {v['n']}): " + ", ".join(f"{k} {fmt(v[k]['kappa'])}/{fmt(v[k]['raw'])}" for k in FEATURES))
    for key, nmx in (("strong_raw", "strong Gemini (own ratings only)"), ("check", "check source (Claude majority)")):
        if S.get("feature_counts", {}).get(key):
            a(f"Feature counts per arm, {nmx}:")
            for arm, v in S["feature_counts"][key].items():
                a(f"  {arm:10s} n {v['_n']}: " + ", ".join(f"{k} {v[k]}" for k in FEATURES))
    for key, nmx in (("vs_primary", "Strong Gemini vs primary"), ("vs_claude", "Strong Gemini vs Claude majority")):
        v = (js.get("strong") or {}).get(key)
        if v:
            a(f"{nmx} (n {v['n']}): " + ", ".join(f"{k} {fmt(v[k]['kappa'])}/{fmt(v[k]['raw'])}" for k in FEATURES))
    if js.get("gemini_vs_claude"):
        v = js["gemini_vs_claude"]
        a(f"Gemini vs Claude majority (n {v['n']}): " + ", ".join(f"{k} {fmt(v[k]['kappa'])}/{fmt(v[k]['raw'])}" for k in FEATURES))
    if S.get("patients"):
        a("Blind patient classification (majority of three) beside the rule:")
        for arm, v in S["patients"].items():
            a(f"  {arm:10s} {v['code']}: Claude raters {v['labels']} -> {v['majority']}; rule {v['rule']}" + ("" if v["agree"] in (True, None) else "   DIFFER")
              + f"; strong Gemini rater: {v.get('gemini_strong')}")
    a("")
    a("SAMPLE TEXTS (first three Part A connected-text prompts, 400 characters):")
    for arm, L2 in S["samples"].items():
        for it, t in L2:
            a(f"  [{arm}] {it}: {t!r}")
    a("")
    a(f"Blind material written: {S['blind_written']}")
    return "\n".join(L) + "\n"


def main(argv):
    src = Path(argv[argv.index("--src") + 1]) if "--src" in argv else SRC
    out = Path(argv[argv.index("--out") + 1]) if "--out" in argv else OUT
    S = analyze(src, out, write_blind_files="--no-blind" not in argv)
    print(out.with_suffix(".txt").read_text())


if __name__ == "__main__":
    main(sys.argv[1:])
