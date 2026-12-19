"""Run 53c analysis (pre-registered: LW600_prereg_run53.md, addenda 1, 2 and 3). run53b_analyze.py on Run 53c's files, plus addendum 3's
reported item (W2 under the mean target on one band in the shuffled batch layout: accuracy in both layouts, items whose status differs).
Original docstring of run53b_analyze.py follows.
Run 53b analysis (pre-registered: LW600_prereg_run53.md, addendum 1 and addendum 2). /usr/bin/python3, stdlib and numpy only.
run53_analyze.py with addendum 2's two mechanical checks (and its added reports):
  prefix check: clean model, largest absolute difference below 1e-3 at every captured layer (unchanged); L0 arms at the band's FIRST layer:
    relative difference ||CH2 - W2|| / ||W2|| below 0.005 at >= 99% of the prefix positions (the last prefix position under the mean target
    excepted), and the same ten selected vectors at >= 99% of those positions; later layers and the W2-against-shuffled-W2 pair (smoke) reported
    without a rule (median, 99th percentile, maximum); at the first layer the differing elements in rounding steps (reported).
  letter check: clean model, a letter token is the most likely next token in >= 90% of the CH2 rows (both orders) and the median of
    P(" A") + P(" B") >= 0.40 (rows: both orders of every item clean-correct on W2 with a CH2 foil; in the smoke: all candidates). The rest of
    the check (accuracy >= 0.85, >= 40 kept items) and the UNREADABLE rule (median letter mass under the mean target < 0.3) are unchanged.
  added prints: counts behind every label (kept items, rows per stream, items with a usable foil) and the letter mass beside every choice score;
    the clean model's five most likely next tokens at the choice position per choice stream.

usage: /usr/bin/python3 experiments/lw600/run53c_analyze.py [--qwen <json>] [--gemma <json>] [--out <prefix>] [--no-write] [--smoke]
Defaults: results/lw600/run53c_parts/{qwen27,gemma27}_run_r53c.json; references results/lw600/run52_parts/<model>_run_r52.json (W2 / W1
reproduction), results/lw600/run34d_parts/qwen27_run_34d.json (BRIDGE-OUT on Qwen), experiments/lw600/data/run52b_forms_v2.json (accepted forms),
and, if it exists, results/lw600/run52b_parts/<model>_run_r52b.json (cross-check of W2-8, reported only). Writes results/lw600/<prefix>_summary.txt
and .json (prefix default run53). --smoke: the smoke files against Run 52's smokes (reproduction, the full clean CH2 check, timings; no readings).

Definitions (the pre-registration's; every label for the mean target (L0mean) and the zero target (L0zero), printed side by side):
  SAID8: one of the item's accepted forms (run52b_forms_v2: Run 22 accept, else the paper's answer) appears in the eight written tokens as a
    whole word, case ignored, accents folded. FIRST: the first token is the target (= W2).
  Choice: m = (logit A - logit B) in order 0 (A correct) + (logit B - logit A) in order 1 (B correct); right if m > 0. Strict: the correct letter
    has the higher logit in both orders. Letter mass: P(" A") + P(" B") per row and order; medians over the rows of both orders.
  Kept items K: CH2 available (a NEAR foil that passed every check), SAID8 under the clean model, right by choice on CH2 under the clean model.
    (The harness keeps only items clean-correct by first token (Run 52's filter, unchanged), so every kept item is also clean-correct by FIRST.)
  Per band and arm on K, control = rand_raw of the band: p2 = SAID8 acc / control's; p2_first the same with FIRST; c2 = (CH2 acc - 0.5) /
    (control's - 0.5); c2sb on K with a SAME-BRIDGE foil; c1 / cB on K with a CH1 / CHB row that is right under the clean model; w2r on K with a
    usable NEAR foil (logit of the answer's first token minus the foil's at W2's last position > 0); G = c2 - p2; R = G / (1 - p2).
    Paired bootstrap over K (10000 resamples, numpy default_rng seed 53, 2.5 / 97.5 percentiles over defined resamples) for G and R (and the
    RAND-DM difference). BRIDGE-OUT: the clean model in place of the control.
  Damage: p2 <= 0.70 (for the zero-target table, p2 under the zero target; both printed). SLIGHT: 0.70 < p2 <= 0.85, no label.
  UNREADABLE band: CH2 acc on K under the control < 0.85, or the median letter mass under the mean target < 0.3; no label, left out of the
    per-model rules.
  Reading 1 per damaged band: PICKED WHERE IT CANNOT BE WRITTEN (c2 >= 0.85, R >= 0.75, R lo > 0.25); LOST EITHER WAY (R <= 0.25, R hi < 0.75);
    else PARTLY. Per model: THE WORD, NOT THE STEP (every damaged band PICKED); THE STEP (a LOST band with c1 >= 0.75 and cB >= 0.75); LOST WITH
    THE HOPS (a LOST band, every LOST band with c1 or cB < 0.75); else MIXED; NOT APPLICABLE without a damaged band. A c1 / cB that cannot be
    computed counts neither as >= 0.75 nor as < 0.75 (such a band makes the model MIXED unless another rule applies).
  Reading 2: per damaged band AHEAD AT THE ANSWER POSITION (w2r >= 0.75; and, if >= 20 kept items have both first tokens in the clean top 10 at
    W2's last position, also w2r >= 0.75 on those items alone) / NOT AHEAD (w2r <= 0.25) / BETWEEN. Model: AHEAD if AHEAD in at least half of the
    damaged bands (with UNEQUAL PROTECTION NOT EXCLUDED if fewer than 20 both-skipped items), NOT AHEAD if NOT AHEAD in at least half.
  Reading 3 (mean target, RAND-DM bands that are PICKED): per kind the damage-matched dose is the dose with p2 nearest the mean target's p2, if
    within 0.15 (a tie goes to the smaller dose); SPECIFIC TO THE OPERATOR (c2 of the dose <= c2 mean - 0.20 and the paired interval of
    c2 mean - c2 dose above 0); NOT SPECIFIC (within 0.10); else UNCLEAR. Band: SPECIFIC if SPECIFIC against both kinds, NOT SPECIFIC if NOT
    SPECIFIC against either, else UNCLEAR (a kind without a matched control is reported with its two nearest doses).
  Reading 4 (BRIDGE-OUT, clean model as reference): Qwen NOT NEEDED FOR THE CHOICE (c2 >= 0.85 and cB >= 0.85 in every BRIDGE-OUT band);
    NEEDED (c2 <= 0.50 in at least one); else IN WORDS. Gemma: numbers only.
  Mechanical checks: W2 and W1 reproduce Run 52 item by item for every band and arm (Gemma: at most 3 items and 0.03 accuracy per condition);
    BRIDGE-OUT W2 / W1 on Qwen reproduce Run 34d's OWNB mean item by item; prefix activations of CH2 equal W2's (largest absolute difference
    below 1e-3) for the clean model and the L0 arms at every captured layer and real prefix position, except the last prefix position under the
    mean target (reported); " A" and " B" single tokens in each tokenizer; clean CH2 accuracy >= 0.85 on the items clean-correct on W2 and median
    letter mass >= 0.5 there; at least 40 kept items per model. Any failure: MECHANICAL FAILURE, no readings for that model.
"""
from __future__ import annotations

import json
import math
import re
import sys
import unicodedata
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
WS = HERE.parents[1]
RES = WS / "results" / "lw600"
MODELS = {"qwen27": {"label": "Qwen3.6-27B", "bands": ["EARLY-O", "MID", "EM", "LATE-P", "HEAVY", "FULL"], "randdm": ["LATE-P", "HEAVY"],
                     "bout": ["EARLY-O", "LATE-W", "FULL"], "smoke_band": "MID"},
          "gemma27": {"label": "Gemma-3-27B-it", "bands": ["EARLY", "LATE-W", "LATE-P", "FULL"], "randdm": ["EARLY", "LATE-W"],
                      "bout": ["EARLY", "LATE-W", "FULL"], "smoke_band": "LATE-W"}}
BAND_RANGE = {"EARLY-O": "24-39", "MID": "40-47", "EM": "24-47", "LATE-P": None, "HEAVY": "28-59", "FULL": None, "EARLY": "24-38", "LATE-W": None}
R34D = {"EARLY-O": "B24-39", "LATE-W": "B40-59", "FULL": "B24-59"}
ARM52 = {"L0mean": "L0|mean", "L0zero": "L0|zero", "rand_raw": "rand_raw|zero"}
TARGETS = (("mean", "L0mean"), ("zero", "L0zero"))
NOISE = (2, 4, 8, 16)
BASIS_K = (8, 16, 32, 64)
NBOOT = 10000
SEED = 53
TOL = {"gemma27": {"items": 3, "acc": 0.03}}
MIN_KEPT = 40
OUT: list = []


def say(s: str = "") -> None:
    print(s)
    OUT.append(s)


def f3(x, sign=False):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "n/a"
    return f"{x:+.3f}" if sign else f"{x:.3f}"


def iv(t):
    return "n/a" if t is None or t[0] is None else f"[{f3(t[0], True)},{f3(t[1], True)}]"


# ------------------------------------------------------------------------------------------------ pure functions (run53_cputest.py tests them)
def fold(s: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", str(s)) if not unicodedata.combining(c)).lower().strip()


def said8(text, forms) -> int:
    if text is None:
        return 0
    t = fold(text)
    for f in forms:
        w = fold(f)
        if w and re.search(r"(?<!\w)" + re.escape(w) + r"(?!\w)", t):
            return 1
    return 0


def m_score(lA, lB):
    """summed margin of the correct letter over the two orders (order 0: A correct; order 1: B correct)"""
    if lA is None or lB is None or None in lA or None in lB:
        return None
    return (lA[0] - lB[0]) + (lB[1] - lA[1])


def strict(lA, lB):
    if lA is None or lB is None or None in lA or None in lB:
        return None
    return int(lA[0] > lB[0] and lB[1] > lA[1])


def median(xs):
    xs = sorted(x for x in xs if x is not None)
    if not xs:
        return None
    n = len(xs)
    return xs[n // 2] if n % 2 else 0.5 * (xs[n // 2 - 1] + xs[n // 2])


def pctl(v):
    """(median, 99th percentile, maximum, n) of a list"""
    if not v:
        return (float("nan"), float("nan"), float("nan"), 0)
    a = np.sort(np.asarray(v, dtype=float))
    return (float(np.median(a)), float(np.percentile(a, 99)), float(a[-1]), len(a))


def ratio(a, b):
    return None if (a is None or b is None or b == 0) else a / b


def cnorm(acc_a, acc_c):
    """(acc - 0.5) / (acc_control - 0.5)"""
    if acc_a is None or acc_c is None or acc_c == 0.5:
        return None
    return (acc_a - 0.5) / (acc_c - 0.5)


def mean(v):
    v = [x for x in v if x is not None]
    return sum(v) / len(v) if v else None


def g_r(c2, p2):
    if c2 is None or p2 is None:
        return None, None
    G = c2 - p2
    return G, (None if p2 == 1 else G / (1 - p2))


def boot_gr(said_a, said_c, ch_a, ch_c, nboot=NBOOT, seed=SEED):
    """paired bootstrap over kept items of G = c2 - p2 and R = G / (1 - p2). Inputs 0/1 lists over the same items. Returns {"G": (lo, hi, nundef),
    "R": (...)}"""
    X = np.array([said_a, said_c, ch_a, ch_c], dtype=float)
    n = X.shape[1]
    if n == 0:
        return {"G": (None, None, nboot), "R": (None, None, nboot)}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(nboot, n))
    M = X[:, idx].mean(-1)
    with np.errstate(divide="ignore", invalid="ignore"):
        p2 = np.where(M[1] > 0, M[0] / M[1], np.nan)
        c2 = np.where(M[3] != 0.5, (M[2] - 0.5) / (M[3] - 0.5), np.nan)
        G = c2 - p2
        Rr = np.where(p2 != 1, G / (1 - p2), np.nan)
    out = {}
    for k, v in (("G", G), ("R", Rr)):
        ok = np.sort(v[~np.isnan(v)])
        m = len(ok)
        out[k] = (float(ok[int(0.025 * m)]), float(ok[int(0.975 * m) - 1]), int(nboot - m)) if m else (None, None, nboot)
    return out


def boot_diff(ch_m, ch_d, ch_c, nboot=NBOOT, seed=SEED):
    """paired bootstrap of c2(mean) - c2(dose), both normalised by the same control"""
    X = np.array([ch_m, ch_d, ch_c], dtype=float)
    n = X.shape[1]
    if n == 0:
        return (None, None, nboot)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(nboot, n))
    M = X[:, idx].mean(-1)
    with np.errstate(divide="ignore", invalid="ignore"):
        d = np.where(M[2] != 0.5, (M[0] - M[1]) / (M[2] - 0.5), np.nan)
    ok = np.sort(d[~np.isnan(d)])
    m = len(ok)
    return (float(ok[int(0.025 * m)]), float(ok[int(0.975 * m) - 1]), int(nboot - m)) if m else (None, None, nboot)


def damage_of(p2):
    if p2 is None:
        return "n/a"
    if p2 <= 0.70:
        return "DAMAGE"
    if p2 <= 0.85:
        return "SLIGHT"
    return "none"


def label_r1(c2, R, R_iv):
    if c2 is None or R is None or R_iv is None or R_iv[0] is None:
        return "NOT AVAILABLE"
    if c2 >= 0.85 and R >= 0.75 and R_iv[0] > 0.25:
        return "PICKED WHERE IT CANNOT BE WRITTEN"
    if R <= 0.25 and R_iv[1] < 0.75:
        return "LOST EITHER WAY"
    return "PARTLY"


def label_r1_model(bands: list):
    """bands: [(label, c1, cB)] for the damaged, readable bands"""
    if not bands:
        return "NOT APPLICABLE"
    labs = [b[0] for b in bands]
    if all(x == "PICKED WHERE IT CANNOT BE WRITTEN" for x in labs):
        return "THE WORD, NOT THE STEP"
    lost = [b for b in bands if b[0] == "LOST EITHER WAY"]
    if any(c1 is not None and cB is not None and c1 >= 0.75 and cB >= 0.75 for _, c1, cB in lost):
        return "THE STEP"
    if lost and all((c1 is not None and c1 < 0.75) or (cB is not None and cB < 0.75) for _, c1, cB in lost):
        return "LOST WITH THE HOPS"
    return "MIXED"


def label_r2(w, w_sub, n_sub):
    if w is None:
        return "NOT AVAILABLE"
    if w >= 0.75:
        if n_sub >= 20 and (w_sub is None or w_sub < 0.75):
            return "BETWEEN (AHEAD on all kept items, not on the both-skipped items)"
        return "AHEAD AT THE ANSWER POSITION"
    if w <= 0.25:
        return "NOT AHEAD"
    return "BETWEEN"


def label_r2_model(labs: list, n_sub: int):
    if not labs:
        return "NOT APPLICABLE"
    a = sum(1 for x in labs if x == "AHEAD AT THE ANSWER POSITION")
    na = sum(1 for x in labs if x == "NOT AHEAD")
    out = []
    if 2 * a >= len(labs):
        out.append("AHEAD" + ("" if n_sub >= 20 else " (UNEQUAL PROTECTION NOT EXCLUDED)"))
    if 2 * na >= len(labs):
        out.append("NOT AHEAD")
    return " and ".join(out) if out else "NEITHER"


def label_r3_kind(c2m, c2d, d_iv):
    if c2m is None or c2d is None:
        return "NOT AVAILABLE"
    if c2d <= c2m - 0.20 and d_iv is not None and d_iv[0] is not None and d_iv[0] > 0:
        return "SPECIFIC TO THE OPERATOR"
    if abs(c2m - c2d) <= 0.10:
        return "NOT SPECIFIC"
    return "UNCLEAR"


def label_r3_band(kinds: dict):
    v = list(kinds.values())
    if len(v) == 2 and all(x == "SPECIFIC TO THE OPERATOR" for x in v):
        return "SPECIFIC"
    if any(x == "NOT SPECIFIC" for x in v):
        return "NOT SPECIFIC"
    return "UNCLEAR"


def match_dose(p2_mean, doses: dict):
    """doses: {name: p2}. The dose nearest p2_mean within 0.15 (tie: the first in the given order = the smaller dose); else (None, two nearest)"""
    cand = [(round(abs(p - p2_mean), 9), i, nm) for i, (nm, p) in enumerate(doses.items()) if p is not None and p2_mean is not None]
    if not cand:
        return None, []
    cand.sort()
    if cand[0][0] <= 0.15:
        return cand[0][2], [c[2] for c in cand[:2]]
    return None, [c[2] for c in cand[:2]]


def label_r4(rows: list):
    """rows: [(c2, cB)] per BRIDGE-OUT band (Qwen)"""
    if not rows:
        return "NOT AVAILABLE"
    if all(c2 is not None and cB is not None and c2 >= 0.85 and cB >= 0.85 for c2, cB in rows):
        return "NOT NEEDED FOR THE CHOICE"
    if any(c2 is not None and c2 <= 0.50 for c2, _ in rows):
        return "NEEDED"
    return "IN WORDS (neither rule met)"


W_CRED = {"qwen27": {"before": 0.55, "WORD+AHEAD": 0.80, "WORD+NOT AHEAD": 0.25, "MIXED": 0.45, "THE STEP": 0.10, "LOST WITH THE HOPS": 0.10},
          "gemma27": {"before": 0.27, "WORD+AHEAD": 0.70, "WORD+NOT AHEAD": 0.20, "MIXED": 0.33, "THE STEP": 0.08, "LOST WITH THE HOPS": 0.10}}


def credence_w(mk, r1, r2):
    c = W_CRED[mk]
    if r1 == "THE WORD, NOT THE STEP":
        if r2.startswith("AHEAD") and "NOT AHEAD" not in r2:
            return c["before"], c["WORD+AHEAD"]
        if r2 == "NOT AHEAD":
            return c["before"], c["WORD+NOT AHEAD"]
        return c["before"], None
    return c["before"], c.get(r1)


# ------------------------------------------------------------------------------------------------ loading
def load(p):
    p = Path(p)
    return json.loads(p.read_text()) if p.exists() else None


def model_view(r: dict, forms: dict):
    """per model: rows of the two stream, the kept-item index per row, forms per row, CH rows"""
    R = r["r53"]
    items = r["items"]
    two = r["streams"]["two"]
    n = two["n"]
    meta = {m["j"]: m for m in R["items"]}
    rows = []
    for i in range(n):
        j = two["row_item"][i]
        it = items[j]
        fe = forms.get(meta[j]["prompt"].strip()) if j in meta else None
        rows.append({"i": i, "j": j, "id": it["id"], "forms": list(fe["two_accept"]) if fe else None})
    return R, rows


def ch_index(R, s):
    """row index in the CH record -> stream row i of the source stream and kept index j (order 0 and 1 must agree)"""
    a, b = R["ch_rows"][s]
    if [(x["i"], x["j"]) for x in a] != [(x["i"], x["j"]) for x in b]:
        raise RuntimeError(f"{s}: the two orders hold different rows")
    return {x["j"]: k for k, x in enumerate(a)}


# ------------------------------------------------------------------------------------------------ main per model
def analyse_model(mk: str, r: dict, forms: dict, ref52: dict, ref34d: dict, ref52b: dict, smoke: bool, summ: dict):
    M = MODELS[mk]
    lab = M["label"]
    R, rows = model_view(r, forms)
    C = R["conds"]
    n = len(rows)
    say(f"\n{'=' * 110}\n{lab} ({mk}) stage {r.get('stage')}: wall {r.get('wall_s', 0) / 60:.1f} min, errors {list((R.get('errors') or {}).keys()) + list((r.get('errors') or {}).keys())}, "
        f"skipped {R.get('skipped')}")
    mech = []
    out = {"model": mk, "mech": mech}
    bad_forms = [x["id"] for x in rows if x["forms"] is None]
    say(f"two-step rows (harness kept items, clean-correct by first token) {n}; forms found for {n - len(bad_forms)} (missing: {bad_forms[:5]})")
    clean = C.get("clean")
    if clean is None:
        say("NO CLEAN CONDITION: nothing to analyse")
        mech.append(("clean condition present", False, ""))
        return out
    # ---------------- SAID8 per condition and row
    def said_rows(cname):
        c = C.get(cname)
        if c is None or "W2_8" not in c:
            return None
        return [said8(c["W2_8"]["gen_text"][i], rows[i]["forms"] or []) if c["W2_8"]["gen_text"][i] is not None else None for i in range(n)]

    def first_rows(cname):
        c = C.get(cname)
        return None if c is None else c["W2"]["vals"]

    chx = {s: ch_index(R, s) for s in ("CH2", "CH2SB", "CH1", "CHB")}

    def ch_rows(cname, s):
        """per kept index j: m (None if no row)"""
        c = C.get(cname)
        if c is None or s not in c:
            return None
        o = c[s]
        return {j: m_score(o["lA"][k], o["lB"][k]) for j, k in chx[s].items()}

    def ch_strict(cname, s):
        c = C.get(cname)
        if c is None or s not in c:
            return None
        o = c[s]
        return {j: strict(o["lA"][k], o["lB"][k]) for j, k in chx[s].items()}

    def ch_mass(cname, s, js):
        c = C.get(cname)
        if c is None or s not in c:
            return None
        o = c[s]
        return median([o["pA"][chx[s][j]][q] + o["pB"][chx[s][j]][q] for j in js if j in chx[s] for q in (0, 1)
                       if o["pA"][chx[s][j]][q] is not None])

    said_clean = said_rows("clean")
    j2i = {x["j"]: x["i"] for x in rows}
    ch2c = ch_rows("clean", "CH2")
    # ---------------- kept items
    K = [x["j"] for x in rows if x["j"] in ch2c and said_clean[x["i"]] == 1 and ch2c[x["j"]] is not None and ch2c[x["j"]] > 0]
    n_ch2 = len(ch2c)
    acc_ch2_clean = mean([int(v > 0) for v in ch2c.values() if v is not None])
    mass_clean = ch_mass("clean", "CH2", list(ch2c))
    lid = {int((R["checks"].get("letters") or {}).get("A", [-1])[0]), int((R["checks"].get("letters") or {}).get("B", [-1])[0])}
    tops = [t for k in chx["CH2"].values() for t in (C["clean"]["CH2"].get("top") or [[None, None]] * (k + 1))[k] if t is not None]
    top_share = (sum(1 for t in tops if t in lid) / len(tops)) if tops else None
    say(f"clean CH2: a letter is the most likely next token in {f3(top_share)} of {len(tops)} rows (both orders)")
    for s_ in ("CH2", "CH2SB", "CH1", "CHB"):
        say(f"  clean {s_} top five next tokens at the choice position (mean probability over rows): {C['clean'].get(s_, {}).get('top5')}")
    say(f"CH2 rows (items with a usable NEAR foil) {n_ch2}; clean SAID8 on all rows {sum(x or 0 for x in said_clean)}/{n}; clean CH2 accuracy {f3(acc_ch2_clean)} "
        f"(strict {f3(mean(list(ch_strict('clean', 'CH2').values())))}), median letter mass {f3(mass_clean)}; KEPT ITEMS {len(K)}")
    for s in ("CH2SB", "CH1", "CHB"):
        cc = ch_rows("clean", s)
        say(f"  clean {s}: rows {len(cc)}, accuracy {f3(mean([int(v > 0) for v in cc.values() if v is not None]))}, median letter mass {f3(ch_mass('clean', s, list(cc)))}")
    w = R["checks"]
    say(f"letters {w.get('letters')}; choice prefix tokens equal the source tokens: {w.get('ch_prefix_tokens_equal')}; foil tokenizer recheck in the container: "
        f"{(w.get('foil_tok_recheck') or {}).get('n_mismatch')} mismatches")
    say(f"example CH2 prompt: {json.dumps((R.get('ch_example') or {}).get('CH2'))[:400]}")
    mech.append(("letters single tokens", bool((w.get("letters") or {}).get("single")), str(w.get("letters"))))
    mech.append(("choice prefix tokens equal W2's", bool(w.get("ch_prefix_tokens_equal")), ""))
    mech.append(("foil tokenizer recheck", (w.get("foil_tok_recheck") or {}).get("n_mismatch") == 0, ""))
    if not smoke:  # in the smoke these are read on all items (full clean check below)
        mech.append(("clean CH2 accuracy >= 0.85 on items clean-correct on W2", acc_ch2_clean is not None and acc_ch2_clean >= 0.85, f3(acc_ch2_clean)))
        mech.append(("median letter mass >= 0.40 (clean CH2; addendum 2)", mass_clean is not None and mass_clean >= 0.40, f3(mass_clean)))
        mech.append(("a letter is the top next token in >= 90% of clean CH2 rows (addendum 2)", top_share is not None and top_share >= 0.90, f3(top_share)))
        mech.append(("at least 40 kept items", len(K) >= MIN_KEPT, str(len(K))))
    # ---------------- reproduction of Run 52 (W2, W1) and Run 34d (BOUT, Qwen)
    say("\nReproduction (W2 = Run 52's two-step stream, W1 = its second-hop stream, item by item):")
    rep_rows = []
    if ref52 is not None:
        for st in ("two", "one"):
            for k in ("row_item", "tgt", "clean_ok"):
                same = r["streams"][st][k] == ref52["streams"][st][k]
                if not same and k == "clean_ok" and mk in TOL:
                    nd = sum(1 for a, b in zip(r["streams"][st][k], ref52["streams"][st][k]) if a != b)
                    same = nd <= TOL[mk]["items"]
                mech.append((f"stream {st} {k} equal to Run 52", same, ""))
        for cname, c in C.items():
            if cname == "clean" or c.get("arm") not in ARM52:
                continue
            for s, st in (("W2", "two"), ("W1", "one")):
                rk = f"{st}|{c['band']}|{ARM52[c['arm']]}"
                rc = ref52["conds"].get(rk)
                if rc is None:
                    continue
                a, b = c[s]["vals"], rc["vals"]
                nd = sum(1 for x, y in zip(a, b) if x != y) if len(a) == len(b) else None
                da = abs(mean(a) - mean(b)) if nd is not None else None
                ok = nd == 0 if mk not in TOL else (nd is not None and nd <= TOL[mk]["items"] and da <= TOL[mk]["acc"] + 1e-12)
                rep_rows.append((rk, nd, da, ok))
                mech.append((f"reproduces Run 52 {rk}", ok, f"{nd} items differ"))
        say(f"  {len(rep_rows)} conditions compared; differing items per condition: {[(x[0], x[1]) for x in rep_rows if x[1]]} ; all within rule: {all(x[3] for x in rep_rows)}")
    else:
        say("  Run 52 reference missing")
        mech.append(("Run 52 reference present", False, ""))
    if mk == "qwen27" and not smoke:
        if ref34d is None:
            mech.append(("Run 34d reference present", False, ""))
        else:
            for b, b34 in R34D.items():
                c = C.get(f"{b}|BOUT")
                for s, st in (("W2", "two"), ("W1", "one")):
                    rc = ref34d["conds"].get(f"{st}|{b34}|OWNB|mean")
                    if c is None or rc is None:
                        mech.append((f"BRIDGE-OUT {b} {s} vs Run 34d present", False, ""))
                        continue
                    nd = sum(1 for x, y in zip(c[s]["vals"], rc["vals"]) if x != y) if len(c[s]["vals"]) == len(rc["vals"]) else None
                    mech.append((f"BRIDGE-OUT {b} {s} reproduces Run 34d {st}|{b34}|OWNB|mean", nd == 0, f"{nd} items differ"))
                    say(f"  BRIDGE-OUT {b} {s} vs Run 34d {b34}: {nd} items differ (acc {f3(c[s]['acc'])} vs {f3(rc['acc'])})")
    # ---------------- prefix activations (addendum 2)
    say("\nPrefix activations of CH2 against W2 (addendum 2). Clean: largest |difference| < 1e-3 at every captured layer. L0 arms, band's first layer: "
        "relative difference < 0.005 at >= 99% of prefix positions and the same ten selected vectors at >= 99% (last prefix position under the mean "
        "target excepted). Later layers reported (median / 99th percentile / maximum of the relative difference):")
    pc = R.get("prefix_check") or {}
    out["prefix"] = {}
    for key in sorted(pc):
        is_mean = key.endswith("|L0mean")
        ent = pc[key]
        if key == "clean":
            worst = max(max(v["max_but_last"], v["max_last"]) for v in ent.values())
            ok = worst < 1e-3
            mech.append(("prefix activations clean", ok, f"max {worst:.3g}"))
            say(f"  clean            " + "; ".join(f"L{l}: max |diff| {max(v['max_but_last'], v['max_last']):.3g}" for l, v in sorted(ent.items(), key=lambda t: int(t[0])))
                + f"  -> {'ok' if ok else 'FAIL'}")
            continue
        band = key.split("|")[0]
        first = str(r["bands"][band][0])
        for l, v in sorted(ent.items(), key=lambda t: int(t[0])):
            q = pctl(v.get("rel") or [])
            line = f"  {key:16s} L{l}: rel median {q[0]:.3g}, p99 {q[1]:.3g}, max {q[2]:.3g} (n {q[3]})"
            if is_mean and v.get("rel_last"):
                ql = pctl(v["rel_last"])
                line += f"; last prefix position (excepted) median {ql[0]:.3g}, max {ql[2]:.3g}"
            if l == first:
                rel = v.get("rel") or []
                share = sum(1 for x in rel if x < 0.005) / len(rel) if rel else None
                ss = v.get("sel_same")
                sshare = ss[0] / ss[1] if ss and ss[1] else None
                ok1 = share is not None and share >= 0.99
                mech.append((f"prefix {key} first layer: rel diff < 0.005 at >= 99% of positions", ok1, f3(share)))
                if v.get("sel_missing") or not ss:
                    line += "; SELECTED SETS NOT AVAILABLE (line dropped)"
                else:
                    mech.append((f"prefix {key} first layer: same ten vectors at >= 99% of positions", sshare >= 0.99, f"{f3(sshare)} ({ss[0]}/{ss[1]})"))
                u = v.get("ulp") or {}
                line += (f" | FIRST LAYER: share < 0.005 {f3(share)} -> {'ok' if ok1 else 'FAIL'}; same selection {f3(sshare)} ({(ss or [0, 0])[0]}/{(ss or [0, 0])[1]})"
                         f"; differing elements {u.get('n_diff')}/{u.get('n_el')} (rounding steps 1: {u.get('steps_1')}, 2: {u.get('steps_2')}, 3-4: {u.get('steps_3-4')}, "
                         f">4: {u.get('steps_>4')}, max {u.get('max_steps')})")
                out["prefix"][key] = {"share_lt_0005": share, "sel_same": sshare, "ulp": u}
            say(line)
    if not pc:
        mech.append(("prefix check present", False, ""))
    sh = R.get("w2_shuffle") or {}
    if sh:
        say("W2 against W2 in a shuffled batch layout (seed 53; reported without a rule): relative difference per position")
        for key in sorted(sh):
            say(f"  {key:16s} batch size {sh[key]['batch_size']}: " + "; ".join(
                f"L{l}: median {pctl(v['rel'])[0]:.3g}, p99 {pctl(v['rel'])[1]:.3g}, max {pctl(v['rel'])[2]:.3g}" for l, v in sorted(sh[key]["layers"].items(), key=lambda t: int(t[0]))))
    failed = [m for m in mech if not m[1]]
    say("\nMECHANICAL CHECKS " + ("PASS" if not failed else f"FAIL: {[(m[0], m[2]) for m in failed][:12]}"))
    out["mech_ok"] = not failed
    out["n_kept"] = len(K)
    # ---------------- timings
    say("\nTimings (s): " + ", ".join(f"{cn} {c.get('secs', 0):.0f} (W2+gen {c['W2']['secs']:.0f}, gen {c['W2'].get('gen_secs', 0):.0f}, CH2 {c.get('CH2', {}).get('secs', 0):.0f}, "
                                      f"CH2SB {c.get('CH2SB', {}).get('secs', 0):.0f}, CH1 {c.get('CH1', {}).get('secs', 0):.0f}, CHB {c.get('CHB', {}).get('secs', 0):.0f})"
                                      for cn, c in C.items()))
    # ---------------- raw accuracies of every stream on all rows
    say("\nRaw accuracies on all rows (W2 FIRST, W2-8 SAID8, W1 FIRST, CH2 / CH2SB / CH1 / CHB by choice), removed norm (W2):")
    for cn, c in C.items():
        sr = said_rows(cn)
        say(f"  {cn:18s} W2 {f3(c['W2']['acc'])}  W2-8 {f3(mean(sr) if sr else None)}  W1 {f3(c['W1']['acc'])}  "
            + "  ".join(f"{s} {f3(mean([int(v > 0) for v in (ch_rows(cn, s) or {}).values() if v is not None]))}" for s in ("CH2", "CH2SB", "CH1", "CHB"))
            + f"  removed {f3(c['W2'].get('removed_old'))}")
    if smoke:
        fc = R.get("full_clean")
        if fc:
            s8 = {i_: said8(t, (forms.get(fc["prompt_of"][i_]) or {}).get("two_accept") or []) for i_, t in fc["gen_text"].items()}
            kept_est = [d["id"] for d in fc["items"] if s8.get(d["id"]) and m_score(d["lA"], d["lB"]) is not None and m_score(d["lA"], d["lB"]) > 0]
            say(f"\nFULL CLEAN CHECK (all candidates): {fc['n_cands']} candidates, clean-correct by first token {fc['n_clean_correct']}, with a CH2 foil {fc['n_ch2']}; "
                f"clean CH2 accuracy {f3(fc['acc'])}, median letter mass {f3(fc['median_letter_mass'])}; clean SAID8 {sum(s8.values())}/{len(s8)}; "
                f"kept items (SAID8 and CH2 right) {len(kept_est)}")
            mech.append(("full clean CH2 accuracy >= 0.85", fc["acc"] is not None and fc["acc"] >= 0.85, f3(fc["acc"])))
            ftops = [t for d in fc["items"] for t in (d.get("top") or []) if t is not None]
            fshare = sum(1 for t in ftops if t in lid) / len(ftops) if ftops else None
            say(f"  full clean: a letter is the most likely next token in {f3(fshare)} of {len(ftops)} rows; top five next tokens (mean probability): {fc.get('top5')}")
            mech.append(("full clean median letter mass >= 0.40 (addendum 2)", fc["median_letter_mass"] is not None and fc["median_letter_mass"] >= 0.40, f3(fc["median_letter_mass"])))
            mech.append(("full clean: a letter is the top token in >= 90% of rows (addendum 2)", fshare is not None and fshare >= 0.90, f3(fshare)))
            mech.append(("full clean kept items >= 40", len(kept_est) >= MIN_KEPT, str(len(kept_est))))
            out["full_clean"] = {"acc": fc["acc"], "mass": fc["median_letter_mass"], "kept": len(kept_est), "said8": sum(s8.values()), "n": len(s8)}
            failed = [m for m in mech if not m[1]]
            say("SMOKE MECHANICAL CHECKS " + ("PASS" if not failed else f"FAIL: {[(m[0], m[2]) for m in failed]}"))
            out["mech_ok"] = not failed
        return out
    if failed:
        say(f"MECHANICAL FAILURE for {lab}: readings not made.")
        return out

    # ---------------- per band, per target
    Kset = set(K)
    Ki = [j2i[j] for j in K]

    def vec_said(cname):
        s = said_rows(cname)
        return None if s is None else [s[i] for i in Ki]

    def vec_first(cname):
        f = first_rows(cname)
        return None if f is None else [f[i] for i in Ki]

    def vec_ch(cname, s, js=None):
        d = ch_rows(cname, s)
        if d is None:
            return None
        return [int(d[j] > 0) if d.get(j) is not None else None for j in (js if js is not None else K)]

    def w2r_vec(cname, key="ln", js=None):
        c = C.get(cname)
        if c is None:
            return None
        o = c["W2"]
        return [(int(o["lt"][j2i[j]] - o[key][j2i[j]] > 0) if o[key][j2i[j]] is not None else None) for j in (js if js is not None else K)]

    sub1 = {s: [j for j in K if j in chx[s] and (ch_rows("clean", s) or {}).get(j) is not None and ch_rows("clean", s)[j] > 0] for s in ("CH1", "CHB")}
    subsb = [j for j in K if j in chx["CH2SB"]]
    ex_last = R["w2_excl_last"]
    meta = {m["j"]: m for m in R["items"]}
    both_skip = [j for j in K if "W2R_tok" in meta[j] and r["items"][j]["target"] in ex_last[j2i[j]] and meta[j]["W2R_tok"] in ex_last[j2i[j]]]
    w2r_K = [j for j in K if "W2R_tok" in meta[j]]
    say(f"\nKept items {len(K)}; with W2R (usable NEAR foil first token) {len(w2r_K)}; both first tokens in the clean top 10 at W2's last position "
        f"{len(both_skip)} ({f3(len(both_skip) / len(w2r_K) if w2r_K else None)}); with SAME-BRIDGE {len(subsb)}; CH1 rows right under the clean model "
        f"{len(sub1['CH1'])}; CHB {len(sub1['CHB'])}")

    def band_stats(cname, ctrl, use_clean_ref=False):
        sa, sc = vec_said(cname), vec_said(ctrl)
        fa, fc_ = vec_first(cname), vec_first(ctrl)
        ca, cc = vec_ch(cname, "CH2"), vec_ch(ctrl, "CH2")
        if None in (sa, sc, ca, cc):
            return None
        p2 = ratio(mean(sa), mean(sc))
        p2f = ratio(mean(fa), mean(fc_))
        c2 = cnorm(mean(ca), mean(cc))
        G, Rr = g_r(c2, p2)
        bs = boot_gr(sa, sc, ca, cc)
        lostpick = [k for k in range(len(K)) if sc[k] == 1 and sa[k] == 0]
        sbA, sbC = vec_ch(cname, "CH2SB", subsb), vec_ch(ctrl, "CH2SB", subsb)
        c1A, c1C = vec_ch(cname, "CH1", sub1["CH1"]), vec_ch(ctrl, "CH1", sub1["CH1"])
        cbA, cbC = vec_ch(cname, "CHB", sub1["CHB"]), vec_ch(ctrl, "CHB", sub1["CHB"])
        wA, wC = w2r_vec(cname, "ln", w2r_K), w2r_vec(ctrl, "ln", w2r_K)
        wsA, wsC = w2r_vec(cname, "ls", [j for j in K if "W2RSB_tok" in meta[j]]), w2r_vec(ctrl, "ls", [j for j in K if "W2RSB_tok" in meta[j]])
        bsA, bsC = w2r_vec(cname, "ln", both_skip), w2r_vec(ctrl, "ln", both_skip)
        st_ = ch_strict(cname, "CH2")
        return {"acc": {"said_a": mean(sa), "said_c": mean(sc), "first_a": mean(fa), "first_c": mean(fc_), "ch2_a": mean(ca), "ch2_c": mean(cc),
                        "ch2_strict_a": mean([st_[j] for j in K]), "sb_a": mean(sbA), "sb_c": mean(sbC), "ch1_a": mean(c1A), "ch1_c": mean(c1C),
                        "chb_a": mean(cbA), "chb_c": mean(cbC), "w2r_a": mean(wA), "w2r_c": mean(wC)},
                "p2": p2, "p2_first": p2f, "c2": c2, "G": G, "R": Rr, "G_iv": bs["G"], "R_iv": bs["R"],
                "c2sb": cnorm(mean(sbA), mean(sbC)), "c1": cnorm(mean(c1A), mean(c1C)), "cB": cnorm(mean(cbA), mean(cbC)),
                "w2r": cnorm(mean(wA), mean(wC)), "w2r_sb": cnorm(mean(wsA), mean(wsC)), "w2r_both_skipped": cnorm(mean(bsA), mean(bsC)),
                "lost_written": len(lostpick), "lost_but_picked": sum(1 for k in lostpick if ca[k] == 1),
                "mass_a": ch_mass(cname, "CH2", K), "mass_c": ch_mass(ctrl, "CH2", K), "removed": C[cname]["W2"].get("removed_old"),
                "mass_sb": ch_mass(cname, "CH2SB", subsb), "mass_ch1": ch_mass(cname, "CH1", sub1["CH1"]), "mass_chb": ch_mass(cname, "CHB", sub1["CHB"]),
                "n": {"K": len(K), "CH2SB": len(subsb), "CH1": len(sub1["CH1"]), "CHB": len(sub1["CHB"]), "W2R": len(w2r_K), "both_skipped": len(both_skip)},
                "said_vec": sa, "ch_vec": ca}

    res = {}
    for b in M["bands"]:
        ctrl = f"{b}|rand_raw"
        res[b] = {}
        for tg, arm in TARGETS:
            res[b][tg] = band_stats(f"{b}|{arm}", ctrl)
        res[b]["ctrl_ch2"] = mean(vec_ch(ctrl, "CH2"))
        res[b]["unreadable"] = (res[b]["ctrl_ch2"] is not None and res[b]["ctrl_ch2"] < 0.85) or (res[b]["mean"] is not None and res[b]["mean"]["mass_a"] is not None and res[b]["mean"]["mass_a"] < 0.3)

    say("\nPer band (kept items; control rand_raw). mean target | zero target:")
    hdr = "p2 (first) | c2 | G [95%] | R [95%] | c2sb c1 cB | w2r (SB, both-skipped) | strict CH2 | letter mass | lost/picked | damage"
    say(f"  {hdr}")
    r1 = {"mean": [], "zero": []}
    r2 = {"mean": [], "zero": []}
    for b in M["bands"]:
        say(f"  {b} (control: SAID8 {f3((res[b]['mean'] or {}).get('acc', {}).get('said_c'))}, CH2 {f3(res[b]['ctrl_ch2'])}){' UNREADABLE' if res[b]['unreadable'] else ''}")
        for tg, _ in TARGETS:
            x = res[b][tg]
            if x is None:
                say(f"    {tg}: not available")
                continue
            dmg = damage_of(x["p2"])
            lbl = label_r1(x["c2"], x["R"], x["R_iv"]) if (dmg == "DAMAGE" and not res[b]["unreadable"]) else ("(UNREADABLE)" if res[b]["unreadable"] else f"({dmg}: no label)")
            l2 = label_r2(x["w2r"], x["w2r_both_skipped"], len(both_skip)) if dmg == "DAMAGE" else "-"
            x["label_r1"], x["label_r2"], x["damage"] = lbl, l2, dmg
            if dmg == "DAMAGE" and not res[b]["unreadable"]:
                r1[tg].append((b, lbl, x["c1"], x["cB"]))
            if dmg == "DAMAGE":
                r2[tg].append((b, l2))
            say(f"    {tg:4s}: p2 {f3(x['p2'])} ({f3(x['p2_first'])}) | c2 {f3(x['c2'])} | G {f3(x['G'], True)} {iv(x['G_iv'])} | R {f3(x['R'], True)} {iv(x['R_iv'])} | "
                f"{f3(x['c2sb'])} {f3(x['c1'])} {f3(x['cB'])} | {f3(x['w2r'])} ({f3(x['w2r_sb'])}, {f3(x['w2r_both_skipped'])}) | {f3(x['acc']['ch2_strict_a'])} | "
                f"{f3(x['mass_a'])} | {x['lost_written']}/{x['lost_but_picked']} | {dmg}")
            say(f"          counts: kept {x['n']['K']} (CH2 rows), CH2SB {x['n']['CH2SB']}, CH1 {x['n']['CH1']}, CHB {x['n']['CHB']}, W2R {x['n']['W2R']}, both-skipped "
                f"{x['n']['both_skipped']}; letter mass: CH2 {f3(x['mass_a'])} (control {f3(x['mass_c'])}), CH2SB {f3(x['mass_sb'])}, CH1 {f3(x['mass_ch1'])}, CHB {f3(x['mass_chb'])}; "
                f"raw choice acc CH2 {f3(x['acc']['ch2_a'])}/{f3(x['acc']['ch2_c'])}, CH2SB {f3(x['acc']['sb_a'])}/{f3(x['acc']['sb_c'])}, CH1 {f3(x['acc']['ch1_a'])}/{f3(x['acc']['ch1_c'])}, "
                f"CHB {f3(x['acc']['chb_a'])}/{f3(x['acc']['chb_c'])} (arm/control)")
            say(f"          -> Reading 1: {lbl}; Reading 2: {l2}   (raw: SAID8 {f3(x['acc']['said_a'])}, FIRST {f3(x['acc']['first_a'])}, CH2 {f3(x['acc']['ch2_a'])}, "
                f"W2R {f3(x['acc']['w2r_a'])} vs control {f3(x['acc']['w2r_c'])}, removed {f3(x['removed'])})")
    out["bands"] = {b: {tg: ({k: v for k, v in x.items() if not k.endswith("_vec")} if isinstance(x, dict) else x) for tg, x in d.items()} for b, d in res.items()}
    say("\nLABELS (mean target | zero target):")
    lab_model = {}
    for tg, _ in TARGETS:
        lm_ = label_r1_model([(l, c1, cB) for _, l, c1, cB in r1[tg]])
        l2m = label_r2_model([l for _, l in r2[tg]], len(both_skip))
        lab_model[tg] = (lm_, l2m)
        say(f"  LABEL READING 1 ({lab}, {tg} target): {lm_}   bands: {[(b, l) for b, l, _, _ in r1[tg]]}")
        say(f"  LABEL READING 2 ({lab}, {tg} target): {l2m}   bands: {r2[tg]}  (both-skipped kept items {len(both_skip)})")
    if mk == "gemma27":
        for tg, _ in TARGETS:
            x = res["EARLY"][tg]
            say(f"  Gemma early band (24-38) alone, {tg} target: {x.get('label_r1') if x else 'n/a'}")
    out["labels"] = {tg: {"r1": lab_model[tg][0], "r2": lab_model[tg][1], "bands_r1": r1[tg], "bands_r2": r2[tg]} for tg, _ in TARGETS}
    # ---------------- Reading 3
    say("\nReading 3 (RAND-DM, mean target; damage-matched control = the dose with p2 nearest the mean target's, within 0.15):")
    r3 = {}
    for b in M["randdm"]:
        xm = res[b]["mean"]
        if xm is None:
            continue
        kinds = {}
        ctrl = f"{b}|rand_raw"
        for kind, doses in (("noise", [f"noise{m}" for m in NOISE]), ("removal", [f"basis{k}" for k in BASIS_K])):
            dd = {}
            for d in doses:
                st_ = band_stats(f"{b}|{d}", ctrl) if f"{b}|{d}" in C else None
                dd[d] = st_
            p2s = {d: (v["p2"] if v else None) for d, v in dd.items()}
            mt, near2 = match_dose(xm["p2"], p2s)
            say(f"  {b} {kind}: " + ", ".join(f"{d} p2 {f3(p2s[d])} c2 {f3(dd[d]['c2'] if dd[d] else None)} (letter mass {f3(dd[d]['mass_a'] if dd[d] else None)}, removed {f3(dd[d]['removed'] if dd[d] else None)})" for d in doses)
                + f"; mean target p2 {f3(xm['p2'])} c2 {f3(xm['c2'])}; matched: {mt or 'none'} (nearest {near2})")
            if mt:
                di = boot_diff(xm["ch_vec"], dd[mt]["ch_vec"], vec_ch(ctrl, "CH2"))
                l3 = label_r3_kind(xm["c2"], dd[mt]["c2"], di)
                say(f"     c2 mean - c2 {mt} = {f3(xm['c2'] - dd[mt]['c2'], True) if dd[mt]['c2'] is not None else 'n/a'} {iv(di)} -> {l3}")
                kinds[kind] = l3
            else:
                kinds[kind] = "NO MATCHED CONTROL"
        picked = xm.get("label_r1") == "PICKED WHERE IT CANNOT BE WRITTEN"
        lb = label_r3_band(kinds) if picked else "NOT APPLICABLE (band not PICKED under the mean target)"
        r3[b] = {"kinds": kinds, "label": lb}
        say(f"  LABEL READING 3 ({lab}, {b}): {lb}   per kind {kinds}")
    out["r3"] = r3
    # ---------------- Reading 4
    say("\nReading 4 (BRIDGE-OUT; clean model as reference; on kept items):")
    rows4 = []
    for b in M["bout"]:
        cn = f"{b}|BOUT"
        if cn not in C:
            say(f"  {b}: missing")
            continue
        sa, ca = vec_said(cn), vec_ch(cn, "CH2")
        sc, cc = vec_said("clean"), vec_ch("clean", "CH2")
        p2 = ratio(mean(sa), mean(sc))
        c2 = cnorm(mean(ca), mean(cc))
        cbA, cbC = vec_ch(cn, "CHB", sub1["CHB"]), vec_ch("clean", "CHB", sub1["CHB"])
        cB = cnorm(mean(cbA), mean(cbC))
        p2f = ratio(mean(vec_first(cn)), mean(vec_first("clean")))
        rows4.append((c2, cB))
        say(f"  {b}: p2 {f3(p2)} (first {f3(p2f)}), c2 {f3(c2)} (letter mass {f3(ch_mass(cn, 'CH2', K))}; n {len(K)}), cB {f3(cB)} (letter mass {f3(ch_mass(cn, 'CHB', sub1['CHB']))}; n {len(sub1['CHB'])}); "
            f"raw SAID8 {f3(mean(sa))}, CH2 {f3(mean(ca))}, CHB {f3(mean(cbA))}; W1 acc {f3(C[cn]['W1']['acc'])}, removed {f3(C[cn]['W2'].get('removed_old'))}")
    l4 = label_r4(rows4) if mk == "qwen27" else "no label (Gemma: no anchor; numbers above)"
    say(f"  LABEL READING 4 ({lab}): {l4}")
    out["r4"] = l4
    # ---------------- Reading 5, 6 and credence
    say(f"\nReading 5 (the paper's operator, zero target): model label {lab_model['zero'][0]}; per band " + "; ".join(f"{b} {res[b]['zero'].get('label_r1') if res[b]['zero'] else 'n/a'}" for b in M["bands"]))
    say("Reading 6 (foil and format), mean target: " + "; ".join(f"{b} c2 {f3(res[b]['mean']['c2'])} c2sb {f3(res[b]['mean']['c2sb'])} strict {f3(res[b]['mean']['acc']['ch2_strict_a'])} vs summed {f3(res[b]['mean']['acc']['ch2_a'])}" for b in M["bands"] if res[b]["mean"]))
    cb, ca_ = credence_w(mk, lab_model["mean"][0], lab_model["mean"][1])
    say(f"CREDENCE W ({lab}): before {cb} -> {ca_ if ca_ is not None else 'no update rule for this combination'}")
    out["credence_w"] = (cb, ca_)
    # ---------------- addendum 3: W2 under the mean target in the shuffled layout (reported without a rule)
    es = R.get("end_shuffle")
    if es:
        cn = f"{es['band']}|L0mean"
        s1, f1 = said_rows(cn), C[cn]["W2"]["vals"]
        s2 = [said8(t, rows[i]["forms"] or []) if t is not None else None for i, t in enumerate(es["gen_text"])]
        f2 = es["vals"]
        for nm, idx in (("all rows", list(range(n))), ("kept items", Ki)):
            df = sum(1 for i in idx if f1[i] != f2[i])
            ds = sum(1 for i in idx if s1[i] != s2[i])
            say(f"\nAddendum 3, {cn} W2 in the shuffled layout (seed 53, batches of {es['batch_size']}), {nm} (n {len(idx)}): FIRST {f3(mean([f1[i] for i in idx]))} "
                f"(record) vs {f3(mean([f2[i] for i in idx]))} (shuffled), status differs for {df}; SAID8 {f3(mean([s1[i] for i in idx]))} vs {f3(mean([s2[i] for i in idx]))}, "
                f"status differs for {ds}")
        out["end_shuffle"] = {"band": es["band"], "first": [mean(f1), mean(f2)], "said8": [mean(s1), mean(s2)],
                              "n_diff_first": sum(1 for a, b in zip(f1, f2) if a != b), "n_diff_said8": sum(1 for a, b in zip(s1, s2) if a != b)}
    else:
        say("\nAddendum 3 shuffled-layout W2: not in the results file")
    # ---------------- reported without a rule
    say("\nReported without a rule:")
    clc = C["clean"].get("CH2", {}).get("cov")
    if clc:
        idx_k = [chx["CH2"][j] for j in K]
        nrow = len(R["ch_rows"]["CH2"][0])
        for b in M["bands"] + [x for x in M["bout"] if x not in M["bands"]]:
            lo, hi = (int(t) for t in (r["bands"][b][0], r["bands"][b][-1])) if "bands" in r and b in r["bands"] else (None, None)
            if lo is None:
                continue
            tot = covs = 0.0
            for l in range(lo, hi + 1):
                lst = clc.get(str(l)) or []
                for o in (0, 1):
                    for k in idx_k:
                        e = lst[o * nrow + k] if o * nrow + k < len(lst) else None
                        if e:
                            tot += e[0]
                            covs += e[1]
            say(f"  coverage (CH2, clean, both orders, kept items) {b} {lo}-{hi}: {f3(covs / tot if tot else None)}")
    for cn, c in C.items():
        o = c.get("CH2") or {}
        if c.get("arm") is None:
            continue
        say(f"  {cn:18s} CH2 removed: appended {f3(o.get('removed_app'))}, prefix {f3(o.get('removed_pre'))}, all {f3(o.get('removed_old'))}; "
            + (f"letter in exclusion list at appended positions {f3(o.get('letter_ex_share_app_pos'))}, letter skipped among appended cells {f3(o.get('letter_skip_share_app_cells'))} "
               f"(in top 10 {f3(o.get('letter_top_share_app_cells'))})" if "letter_counts" in o else "")
            + "; removed per stream " + ", ".join(f"{s} {f3((c.get(s) or {}).get('removed_old'))}" for s in ("W2", "W1", "CH2SB", "CH1", "CHB")))
    # ---------------- cross-check with Run 52b (reported only)
    if ref52b is not None:
        agree = []
        for cn, c in C.items():
            rk = "clean" if cn == "clean" else (f"two|{c['band']}|{ARM52[c['arm']]}" if c.get("arm") in ARM52 else None)
            if rk is None:
                continue
            mine = c["W2_8"]["gen"]
            other = ref52b["streams"]["two"].get("gen_clean") if rk == "clean" else (ref52b["conds"].get(rk) or {}).get("gen")
            if other:
                agree.append((cn, sum(1 for a, b in zip(mine, other) if a == b), len(mine)))
        say(f"  W2-8 against Run 52b's two-step eight-token replies (same tokens): {agree}")
    out["items_kept"] = [rows[j2i[j]]["id"] for j in K]
    return out


def main(argv):
    def opt(name, default=None):
        return argv[argv.index(name) + 1] if name in argv else default

    smoke = "--smoke" in argv
    st = "smoke" if smoke else "run"
    forms = json.loads((HERE / "data" / "run52b_forms_v2.json").read_text())["items"]
    paths = {"qwen27": opt("--qwen", str(RES / "run53c_parts" / f"qwen27_{st}_r53c.json")), "gemma27": opt("--gemma", str(RES / "run53c_parts" / f"gemma27_{st}_r53c.json"))}
    summ = {"stage": st, "models": {}}
    OUT.clear()
    say(f"Run 53c analysis ({st}). Pre-registration LW600_prereg_run53.md + addenda 1, 2 and 3.")
    for mk in MODELS:
        r = load(paths[mk])
        if r is None:
            say(f"\n{MODELS[mk]['label']}: no results file {paths[mk]}")
            continue
        ref52 = load(opt(f"--ref52{mk[0]}", str(RES / "run52_parts" / f"{mk}_{st}_r52.json")))
        ref34d = load(str(RES / "run34d_parts" / "qwen27_run_34d.json")) if mk == "qwen27" else None
        ref52b = load(str(RES / "run52b_parts" / f"{mk}_run_r52b.json")) if not smoke else None
        summ["models"][mk] = analyse_model(mk, r, forms, ref52, ref34d, ref52b, smoke, summ)
    if "--no-write" not in argv:
        pre = opt("--out", "run53c" + ("_smoke" if smoke else ""))
        (RES / f"{pre}_summary.txt").write_text("\n".join(OUT) + "\n")
        (RES / f"{pre}_summary.json").write_text(json.dumps(summ, indent=1, default=str))
        print(f"wrote {pre}_summary.txt / .json")


if __name__ == "__main__":
    main(sys.argv[1:])
