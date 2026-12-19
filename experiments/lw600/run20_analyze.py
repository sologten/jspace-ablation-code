"""lw600 Run 20 analysis (experiments/lw600/run20_chatmu.py). numpy only.

usage:  /usr/bin/python3 experiments/lw600/run20_analyze.py [run|smoke] [--res DIR] [--files a.json,b.json]
reads   <res>/run20_parts/qwen27_<stage>.json, or the two-container files qwen27_<stage>_B.json and qwen27_<stage>_C.json (merged; --files
        names them explicitly); Run 19a's results/lw600/run19a_parts/qwen27_run.json (bit-identity of the raw-means anchor, run stage);
        the item files; experiments/lw600/data/run15_name_words_zipf.json (word check fallback for outputs without a wordfreq zipf)
writes  <res>/run20_summary.{txt,json} and <res>/run20_plot.json (run20_smoke_* for the smoke); JSON keeps 4 decimals. <res> defaults to
        results/lw600

B (naming battery, Run 5's kept items; Run 19a's definitions): NAME greedy (Wilson 95%), failures split into real word (wordfreq zipf >= 2
  or an item word), fragment, empty, degenerate (Run 5's rule) and non-Latin; one-word share; RECOG, PROP and hard-foil accuracy and
  retained margin (item bootstrap); FOK P(yes) for real kept items, unnamed kept items (the arm's NAME failures) and made-up items, and
  d' real vs made-up; A/B letter mass; flip and KL on the 300 raw and the 300 chat-wrapped texts; removed norm; format flags (letter
  mass or one-word share below half of clean's). Paired item-bootstrap differences: J chat - J raw, LL - J chat, rs - J chat. Anchor:
  jin|29-59|k10|raw against Run 19a's jin|29-59|k10, prompt by prompt.
C (two-step battery, Run 16's kept items): stated answer (first content word, run20_chatmu.score_state) exact, lenient (rejects "not X")
  and anywhere; failure kinds (run20_chatmu.fail_kind); cue condition; cue rescue (stated failures that the cue answers); A/B answer
  and A/B bridge accuracy, retained margin and letter mass; bridge naming; step-0 log-odds gold vs foil (and kept share of clean's),
  rank of the gold's first token, P(newline), P(<think>); flips; removed norm. Per task and pooled.
D (two-step items): production accuracy (stated, lenient) against the A/B answer margin kept, for clean, dis k_d 2, 4, 8 and LL (the
  line, least squares through those five points) and for J chat, J raw and J 24-59; J minus the line at J's margin with an item
  bootstrap 95% CI (every point and the line refitted in each resample). Also with exact scoring and pooled over all three tasks.
"""
from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
_real_modal = sys.modules.get("modal")
sys.modules["modal"] = None  # the run modules' Modal blocks are skipped
import analyze_anomia as A5  # noqa: E402
import lesion_anomia as LA  # noqa: E402
import run20_chatmu as R20  # noqa: E402

if _real_modal is not None:
    sys.modules["modal"] = _real_modal
else:
    sys.modules.pop("modal", None)

WS = HERE.parents[1]
J_CHAT, J_RAW, LL, RS = R20.J_CHAT, R20.J_RAW, R20.LL_ARM, "rs|29-59|k10|chat"
DIS = ["dis|29-59|kd2|chat", "dis|29-59|kd4|chat", "dis|29-59|kd8|chat"]
J24, J16, MMS = "jin|24-59|k10|chat", "jin|16-59|k10|chat", "mms|29-59|k10|raw"
LINE_ARMS = ["clean"] + DIS + [LL]
J_POINTS = [J_CHAT, J_RAW, J16, J24, MMS]
PAIRS_B = [("J chat - J raw", J_CHAT, J_RAW), ("LL - J chat", LL, J_CHAT), ("rs - J chat", RS, J_CHAT), ("rs - LL", RS, LL),
           ("J 29-49 - J chat", "jin|29-49|k10|chat", J_CHAT), ("J 24-49 - J chat", "jin|24-49|k10|chat", J_CHAT),
           ("J 16-49 - J chat", "jin|16-49|k10|chat", J_CHAT), ("J 24-59 - J chat", J24, J_CHAT), ("J 16-59 - J chat", J16, J_CHAT),
           ("J 50-59 - J chat", "jin|50-59|k10|chat", J_CHAT), ("J 16-28 - J chat", "jin|16-28|k10|chat", J_CHAT),
           ("rs 24-59 - J 24-59", "rs|24-59|k10|chat", J24)]
RUN19A_J10_NAME = 0.477  # Run 19a's jin|29-59|k10 NAME greedy on the 153 kept items (raw means), for the key answers
WORD = re.compile(r"^[A-Za-z][A-Za-z'\-]+$")
NB = 2000


def _opt(argv, name, default=None):
    return argv[argv.index(name) + 1] if name in argv else default


def dpr(a, b):
    if len(a) < 2 or len(b) < 2:
        return None
    v = (np.var(a, ddof=1) + np.var(b, ddof=1)) / 2
    return float((np.mean(a) - np.mean(b)) / math.sqrt(v)) if v > 0 else None


def boot_ci(fn, n, seed=0, nb=NB):
    pt = fn(np.arange(n))
    if n < 2:
        return {"point": pt, "lo": None, "hi": None}
    rng = np.random.default_rng(seed)
    dr = np.array([fn(rng.integers(0, n, n)) for _ in range(nb)], dtype=float)
    dr = dr[np.isfinite(dr)]
    lo, hi = np.quantile(dr, [0.025, 0.975]) if dr.size else (np.nan, np.nan)
    return {"point": pt, "lo": float(lo), "hi": float(hi)}


def text_rec(t):
    """{own: own format (300 texts), raw/chat: flip, kl, removed, n (the other format: 100-text subset)}"""
    if not t:
        return None
    o = {"own": t.get("own", "raw")}
    for f in ("raw", "chat"):
        if f in t:
            o[f] = {k_: t[f].get(k_) for k_ in ("flip", "kl", "removed", "sub_flip", "rest_flip")}
            o[f]["n"] = t[f].get("n") or len(t[f].get("agree", {})) or None
    return o


def flip_s(r):
    t = r.get("text")
    if not t:
        return "  0.000 (clean)   "
    own = t["own"]
    oth = "raw" if own == "chat" else "chat"
    return f"{own[0]} {t[own]['flip']:.3f} ({t[oth]['flip']:.3f})"


def ratio(a, b):
    return float(np.mean(a) / np.mean(b)) if len(a) and np.mean(b) != 0 else float("nan")


def load(stage, res, files=None):
    pdir = res / "run20_parts"
    if files:
        fs = [pdir / f if not Path(f).is_absolute() else Path(f) for f in files]
    elif (pdir / f"qwen27_{stage}.json").exists():
        fs = [pdir / f"qwen27_{stage}.json"]
    else:
        fs = [p for p in (pdir / f"qwen27_{stage}_B.json", pdir / f"qwen27_{stage}_C.json") if p.exists()]
    if not fs:
        raise SystemExit(f"no Run 20 results for stage {stage} in {pdir}")
    ds = [json.load(open(p)) for p in fs]
    d = ds[0]
    d["files"] = [p.name for p in fs]
    d["text_other"] = {}
    for e in ds[1:]:
        for sn, v in e.get("anomia", {}).items():
            d["anomia"].setdefault(sn, v)
            for c, o in v["conds"].items():
                d["anomia"][sn]["conds"].setdefault(c, o)
        for sn, v in e.get("th", {}).items():
            d["th"].setdefault(sn, v)
            for c, o in v["conds"].items():
                d["th"][sn]["conds"].setdefault(c, o)
        for key in ("items", "th_items"):
            if key in e and key not in d:
                d[key] = e[key]
        for c, t in e.get("text", {}).items():
            if c in d["text"]:
                d["text_other"][c] = t
            else:
                d["text"][c] = t
        for key in ("removed", "seconds", "exempt"):
            for c, v in e.get(key, {}).items():
                d[key].setdefault(c, {}).update(v)
        for c, s in e.get("arm_specs", {}).items():
            d["arm_specs"].setdefault(c, s)
        d["arms"] += [c for c in e["arms"] if c not in d["arms"]]
        d["skipped"] += e.get("skipped", [])
        d["wall_s"] = d.get("wall_s", 0) + e.get("wall_s", 0)
        d["usd_est"] = d.get("usd_est", 0) + e.get("usd_est", 0)
        if e.get("ll"):
            d.setdefault("ll_other", e["ll"])
            if not d.get("ll"):
                d["ll"] = e["ll"]
    return d


# ======================================================================================================= B. naming battery
def part_b(d, zp, out, L):
    A = d["anomia"]
    if not A or not A.get("a_name", {}).get("conds"):
        return {}
    items = json.load(open(WS / LA.ITEMS_REL))["items"]
    if LA.items_sha(WS / LA.ITEMS_REL) != d["items"]["sha256"]:
        raise SystemExit("anomia item file changed since the run")
    idx = d["items"]["idx_run"]
    its = [items[i] for i in idx]
    n = len(idx)
    ki = set(d["items"]["keep_items"])
    keep = np.array([i in ki for i in idx])
    kept_ix = np.flatnonzero(keep)
    nk = len(kept_ix)
    arms = [c for c in d["arms"] if c in A["a_name"]["conds"]]
    vocab = set()
    for it in items:
        for key in ("name", "foil_name"):
            if it.get(key):
                vocab.add(str(it[key]).lower())
        for key in ("accept", "name_forms", "foil_forms"):
            vocab.update(str(w).lower() for w in it.get(key, []) or [])

    def zf(o, w):
        z = o.get("zipf")
        return z if z is not None else zp.get(w)

    def real(o, w):
        z = zf(o, w)
        return bool(w) and (w in vocab or LA.word_in(w, vocab) or (z is not None and z >= R20.ZIPF_WORD))

    def fail_name(o):
        t = (o.get("text") or "").strip()
        if not t:
            return "empty"
        if LA.degenerate(t):
            return "degenerate"
        w = LA.first_word(t)
        if not w:
            return "empty"
        if re.search(r"[^\x00-\x7f]", w):
            return "non_latin"
        return "real_word" if real(o, w) else "fragment"

    def one_word(o):
        t = (o.get("text") or "").strip()
        core = re.sub(r"[.!,;:]+$", "", t)
        return bool(t) and "\n" not in t and bool(WORD.match(core)) and real(o, core.lower())

    def zz(sn, c, m, key="pos"):
        z = np.full((m, 2), np.nan)
        cc = A[sn]["conds"][c]
        for j, r in enumerate(A[sn]["rows"]):
            o = cc.get(str(j))
            if o is not None:
                z[r[key], r["order"]] = o["z"]
        return z

    def both(z):
        return (z[:, 0] > 0) & (z[:, 1] < 0)

    fr = A["fok"]["rows"]
    npos = max(r["pos"] for r in fr) + 1
    real_pos = {r["idx"]: r["pos"] for r in fr if r["kind"] == "real"}
    fic_pos = sorted({r["pos"] for r in fr if r["kind"] == "fic"})
    kept_pos = [real_pos[idx[p]] for p in kept_ix]
    mh = len(d["hard"]) if not d["stage"] == "smoke" else len({r["pos"] for r in A.get("hard", {}).get("rows", [])})
    ZS, recs = {}, {}
    for c in arms:
        nm = A["a_name"]["conds"][c]
        ok = np.array([bool(nm.get(str(p), {}).get("correct", 0)) for p in kept_ix])
        fails = [fail_name(nm[str(p)]) for p, o_ in zip(kept_ix, ok) if not o_ and str(p) in nm]
        ow = [one_word(nm[str(p)]) for p in kept_ix if str(p) in nm]
        r = {"spec": d["arm_specs"].get(c, {"mode": "clean"}), "name_greedy": A5.wilson(int(ok.sum()), nk),
             "name_first_token": A5.wilson(int(sum(bool(nm[str(p)].get("top_gold")) for p in kept_ix if str(p) in nm)), nk),
             "name_fail": {k_: int(sum(f == k_ for f in fails)) for k_ in ("real_word", "fragment", "empty", "degenerate", "non_latin")},
             "n_fail": len(fails), "one_word_share": float(np.mean(ow)) if ow else None,
             "name_margin_mean": float(np.mean([nm[str(p)]["margin"] for p in kept_ix if str(p) in nm]))}
        r["name_fail_share"] = {k_: (v / len(fails) if fails else None) for k_, v in r["name_fail"].items()}
        ZS[c] = {"cor": ok.astype(float)}
        for sn, m_ in (("a_recog", n), ("a_prop", n), ("hard", mh)):
            if sn not in A or c not in A[sn]["conds"]:
                continue
            z, z0 = zz(sn, c, m_), zz(sn, "clean", m_)
            if sn != "hard":
                z, z0 = z[keep], z0[keep]
            s, s0 = (z[:, 0] - z[:, 1]) / 2, (z0[:, 0] - z0[:, 1]) / 2
            key = sn[2:] if sn.startswith("a_") else sn
            ZS[c][key] = (s, s0)
            r[key] = {"acc": A5.wilson(int(both(z).sum()), len(s)), "retained": boot_ci(lambda ix, s=s, s0=s0: ratio(s[ix], s0[ix]), len(s))}
        z = zz("fok", c, npos)
        py, y = A5.pyes(z), (z[:, 0] - z[:, 1]) / 2
        ZS[c]["fok_y"] = y
        un_pos = [real_pos[idx[p]] for p, o_ in zip(kept_ix, ok) if not o_]
        r["fok"] = {"dprime_real_vs_madeup": dpr(y[kept_pos], y[fic_pos]), "p_yes_real": float(np.nanmean(py[kept_pos])),
                    "p_yes_unnamed": float(np.nanmean(py[un_pos])) if un_pos else None, "n_unnamed": len(un_pos),
                    "p_yes_madeup": float(np.nanmean(py[fic_pos]))}
        mass = {}
        for sn in ("a_recog", "a_prop", "hard", "fok"):
            if sn not in A or c not in A[sn]["conds"]:
                continue
            cc, vals = A[sn]["conds"][c], []
            for j, rw in enumerate(A[sn]["rows"]):
                o = cc.get(str(j))
                if o is None:
                    continue
                if sn == "fok" and rw["kind"] == "real" and rw["idx"] not in ki:
                    continue
                if sn in ("a_recog", "a_prop") and rw["item"] not in ki:
                    continue
                vals.append(o["mass"])
            mass[sn[2:] if sn.startswith("a_") else sn] = float(np.mean(vals)) if vals else None
        r["ab_mass"] = mass
        rem = [d["removed"].get(c, {}).get(sn) for sn in R20.B_SETS]
        rem = [v for v in rem if v is not None]
        r["removed_mean"] = float(np.mean(rem)) if rem else None
        t = d["text"].get(c)
        r["text"] = text_rec(t)
        r["seconds_B"] = float(sum(v for sn, v in d["seconds"].get(c, {}).items() if sn in R20.B_SETS))
        recs[c] = r
    cl = recs.get("clean")
    for c, r in recs.items():
        flags = []
        if cl and r["one_word_share"] is not None and cl["one_word_share"] and r["one_word_share"] < 0.5 * cl["one_word_share"]:
            flags.append("one-word share")
        for k_, v in r["ab_mass"].items():
            if cl and v is not None and cl["ab_mass"].get(k_) and v < 0.5 * cl["ab_mass"][k_]:
                flags.append(f"A/B mass {k_}")
        r["format_flags"] = flags
        r["format_ok"] = not flags
    # ---------------------------------------------------------------- paired differences (same items)
    paired = {}
    kp, fp = np.array(kept_pos), np.array(fic_pos)
    for lab, ca, cb in PAIRS_B:
        if ca not in ZS or cb not in ZS:
            continue
        pr = {"name": boot_ci(lambda ix, a=ZS[ca]["cor"], b=ZS[cb]["cor"]: float(a[ix].mean() - b[ix].mean()), nk)}
        for key in ("recog", "prop", "hard"):
            if key in ZS[ca] and key in ZS[cb]:
                sa, s0 = ZS[ca][key]
                sb, _ = ZS[cb][key]
                pr[key + "_retained"] = boot_ci(lambda ix, sa=sa, sb=sb, s0=s0: ratio(sa[ix], s0[ix]) - ratio(sb[ix], s0[ix]), len(sa))
        ya, yb = ZS[ca]["fok_y"], ZS[cb]["fok_y"]
        if len(kp) > 1 and len(fp) > 1:
            rng = np.random.default_rng(1)
            bs = []
            for _ in range(NB):
                a_, b_ = kp[rng.integers(0, len(kp), len(kp))], fp[rng.integers(0, len(fp), len(fp))]
                x1, x2 = dpr(ya[a_], ya[b_]), dpr(yb[a_], yb[b_])
                if x1 is not None and x2 is not None:
                    bs.append(x1 - x2)
            p1, p2 = dpr(ya[kp], ya[fp]), dpr(yb[kp], yb[fp])
            if bs and p1 is not None and p2 is not None:
                lo, hi = np.quantile(bs, [0.025, 0.975])
                pr["fok_dprime"] = {"point": p1 - p2, "lo": float(lo), "hi": float(hi)}
        paired[lab] = pr
    # ---------------------------------------------------------------- anchor: Run 19a's jin|29-59|k10 and clean, prompt by prompt
    anchor = None
    p19 = WS / "results" / "lw600" / "run19a_parts" / "qwen27_run.json"
    if d["stage"] == "run" and p19.exists():
        e = json.load(open(p19))
        anchor = {}
        for mine, theirs in ((J_RAW, "jin|29-59|k10"), ("clean", "clean")):
            if mine not in arms:
                continue
            blk = {}
            for sn in R20.B_SETS:
                a1, a2 = A.get(sn, {}).get("conds", {}).get(mine), e["anomia"].get(sn, {}).get("conds", {}).get(theirs)
                if not a1 or not a2:
                    continue
                common = sorted(set(a1) & set(a2), key=int)
                diff = {}
                for key in ("z", "mass", "margin"):
                    v = [abs(a1[i][key] - a2[i][key]) for i in common if key in a1[i] and key in a2[i]]
                    if v:
                        diff[key] = float(max(v))
                txt = [a1[i].get("text") == a2[i].get("text") for i in common if "text" in a1[i]]
                same = all(a1[i] == {k_: v_ for k_, v_ in a2[i].items()} or all(a1[i].get(k_) == a2[i].get(k_) for k_ in a2[i]) for i in common)
                blk[sn] = {"n_common": len(common), "n_mine": len(a1), "n_19a": len(a2), "identical": bool(same and len(common) == len(a1) == len(a2)),
                           "max_abs_diff": diff, "text_same": (int(sum(txt)), len(txt)) if txt else None}
            if mine == J_RAW and d["text"].get(J_RAW):
                blk["text_flip"] = {"run20_raw": d["text"][J_RAW]["raw"]["flip"], "run19a": e["text"].get(theirs, {}).get("flip"),
                                    "identical": d["text"][J_RAW]["raw"]["flip"] == e["text"].get(theirs, {}).get("flip")}
            anchor[mine] = blk
    out["B"] = {"n_items": n, "n_kept": nk, "n_hard": mh, "n_madeup": len(fic_pos), "arms": recs, "paired": paired, "anchor_vs_run19a": anchor}
    # ---------------------------------------------------------------- text
    a = L.append
    a("")
    a(f"B. Naming battery: {nk} kept items (lesion arms), {mh} hard foils, {len(fic_pos)} made-up descriptions. Lesion at every real position of "
      "every band layer and step; means raw (Runs 7-19a) or chat (this run).")
    a("flip: own format on the 300 texts (c = chat-wrapped for chat means, r = raw for raw means), other format on the 100-text subset in brackets")
    a("arm                  | flip              | NAME   [95% CI]       | fails: real frag empty degen nonlat | 1-word | letters RECOG | RECOG acc (kept) "
      "| PROP acc (kept) | hard acc (kept) | FOK d' | P(yes) real/unnamed/made-up | removed | format")
    for c, r in recs.items():
        g = r["name_greedy"]
        nf = r["name_fail"]
        fo = r["fok"]
        un = f"{fo['p_yes_unnamed']:.2f}" if fo["p_yes_unnamed"] is not None else " -- "
        dd = f"{fo['dprime_real_vs_madeup']:.2f}" if fo["dprime_real_vs_madeup"] is not None else " -- "

        def acc_s(key):
            if key not in r:
                return "      --       "
            return f"{100*r[key]['acc']['p']:5.1f}% ({r[key]['retained']['point']:.2f})"

        a(f"{c:20s} | {flip_s(r)} | {100*g['p']:5.1f}% [{100*g['lo']:4.1f}, {100*g['hi']:5.1f}] | "
          f"{nf['real_word']:4d} {nf['fragment']:4d} {nf['empty']:5d} {nf['degenerate']:5d} {nf['non_latin']:6d} | "
          f"{100*(r['one_word_share'] or 0):5.1f}% | {(r['ab_mass'].get('recog') or 0):.3f}         | {acc_s('recog')}  | {acc_s('prop')} | {acc_s('hard')} | "
          f"{dd}  | {fo['p_yes_real']:.2f} / {un} / {fo['p_yes_madeup']:.2f}        | {(r['removed_mean'] or 0):.4f}  | "
          + ("ok" if r["format_ok"] else "BROKEN: " + ", ".join(r["format_flags"])))
    if paired:
        a("Paired differences on the same items (item bootstrap 95% CI): NAME accuracy, retained margins, FOK d'")
        for lab, pr in paired.items():
            a(f"  {lab}: " + "; ".join(f"{k_} {v['point']:+.3f} [{v['lo']:+.3f}, {v['hi']:+.3f}]" for k_, v in pr.items() if v.get("lo") is not None))
    if anchor is not None:
        for mine, blk in anchor.items():
            a(f"Anchor {mine} vs Run 19a: " + "; ".join(
                f"{sn} {'identical' if v.get('identical') else 'DIFFERS'} (n {v.get('n_common')}, max |diff| {v.get('max_abs_diff')}"
                + (f", text {v['text_same'][0]}/{v['text_same'][1]}" if v.get("text_same") else "") + ")" for sn, v in blk.items() if sn != "text_flip")
              + (f"; text flip {blk['text_flip']['run20_raw']:.4f} vs {blk['text_flip']['run19a']} ({'identical' if blk['text_flip']['identical'] else 'differs'})"
                 if blk.get("text_flip") else ""))
    elif d["stage"] == "run":
        a("Anchor check skipped: Run 19a's results file is not in results/lw600/run19a_parts")
    return recs


# ======================================================================================================= C. two-step battery
def part_c(d, out, L):
    TH = d["th"]
    if not TH or not TH.get("th_state", {}).get("conds"):
        return {}, None
    DATA = json.load(open(WS / R20.TH_REL))
    if LA.items_sha(WS / R20.TH_REL) != d["th_items"]["sha256"]:
        raise SystemExit("two-step item file changed since the run")
    byid = {it["id"]: it for it in DATA["items"]}
    th = [byid[i] for i in d["th_items"]["ids"]]
    tasks = np.array(d["th_items"]["tasks"])
    n = len(th)
    vocab = set()
    for it in DATA["items"]:
        for key in ("answer", "answer_disp", "foil", "bridge", "bridge_disp", "bridge_foil"):
            if it.get(key):
                vocab.update(R20.words(str(it[key])))
        for key in ("accept", "bridge_accept"):
            for w in it.get(key, []) or []:
                vocab.update(R20.words(str(w)))
    arms = [c for c in d["arms"] if c in TH["th_state"]["conds"]]

    def gen_scores(sn, c, ans_key, acc_key):
        """per row: exact, lenient, anywhere, kind, lead_newline, had_think, n_new, stop (rows of the set, NaN where missing)"""
        rows = TH[sn]["rows"]
        cc = TH[sn]["conds"].get(c, {})
        o = []
        for j, rw in enumerate(rows):
            r = cc.get(str(j))
            if r is None:
                o.append(None)
                continue
            it = th[rw["item"]]
            ans = it[ans_key]
            acc = list(it.get(acc_key, []) or [])
            s = R20.score_state(r["text_raw"], ans, acc)
            s["kind"] = R20.fail_kind(r["text_raw"], bool(s["lenient"]), r.get("zipf"), vocab)
            s.update({"n_new": r.get("n_new"), "stop": r.get("stop"), "lodds": r.get("lodds"), "rank": r.get("rank"), "lp_gold": r.get("lp_gold"),
                      "top_gold": r.get("top_gold"), "p_nl": r.get("p_nl"), "p_think": r.get("p_think"), "item": rw["item"]})
            o.append(s)
        return o

    def ab_s(sn, c):
        """per item: s = (z0 - z1) / 2 (gold is A in order 0), both-orders correct, mean letter mass; NaN where missing"""
        rows = TH[sn]["rows"]
        cc = TH[sn]["conds"].get(c, {})
        z = np.full((n, 2), np.nan)
        m = np.full((n, 2), np.nan)
        for j, rw in enumerate(rows):
            r = cc.get(str(j))
            if r is not None:
                z[rw["item"], rw["order"]] = r["z"]
                m[rw["item"], rw["order"]] = r["mass"]
        return (z[:, 0] - z[:, 1]) / 2, (z[:, 0] > 0) & (z[:, 1] < 0), np.nanmean(m, 1)

    P = {}  # per arm per-item arrays for D
    recs = {}
    for c in arms:
        st = gen_scores("th_state", c, "answer", "accept")
        cu = gen_scores("th_cue", c, "answer", "accept")
        bn = gen_scores("th_brname", c, "bridge", "bridge_accept")
        le = np.array([s["lenient"] if s else np.nan for s in st], float)
        ex = np.array([s["exact"] if s else np.nan for s in st], float)
        an = np.array([s["anywhere"] if s else np.nan for s in st], float)
        s_ab, ok_ab, m_ab = ab_s("th_ab", c)
        s_br, ok_br, m_br = ab_s("th_brab", c)
        P[c] = {"le": le, "ex": ex, "s_ab": s_ab}
        r = {"spec": d["arm_specs"].get(c, {"mode": "clean"})}
        kinds = [s["kind"] for s in st if s]
        fails = [k_ for k_ in kinds if k_ != "ok"]
        r["state"] = {"exact": A5.wilson(int(np.nansum(ex)), int(np.sum(np.isfinite(ex)))), "lenient": A5.wilson(int(np.nansum(le)), int(np.sum(np.isfinite(le)))),
                      "anywhere": float(np.nanmean(an)), "n_fail": len(fails),
                      "fail_kinds": {k_: int(sum(f == k_ for f in fails)) for k_ in R20.FAIL_KINDS},
                      "lead_newline": float(np.mean([s["lead_newline"] for s in st if s])), "had_think": float(np.mean([s["had_think"] for s in st if s])),
                      "n_new_mean": float(np.mean([s["n_new"] for s in st if s])), "stop": {k_: int(sum(s["stop"] == k_ for s in st if s)) for k_ in ("eos", "done", "max")},
                      "by_task": {t: {"lenient": float(np.nanmean(le[tasks == t])), "exact": float(np.nanmean(ex[tasks == t])), "n": int((tasks == t).sum())}
                                  for t in R20.TH_TASKS if (tasks == t).any()}}
        lo_ = [s["lodds"] for s in st if s and s.get("lodds") is not None]
        rk = [s["rank"] for s in st if s and s.get("rank") is not None]
        r["step0"] = {"lodds_mean": float(np.mean(lo_)) if lo_ else None, "rank_median": float(np.median(rk)) if rk else None,
                      "rank1": float(np.mean([x == 1 for x in rk])) if rk else None, "rank_le10": float(np.mean([x <= 10 for x in rk])) if rk else None,
                      "top_gold": float(np.mean([s["top_gold"] for s in st if s])), "p_newline": float(np.mean([s["p_nl"] for s in st if s])),
                      "p_think": float(np.mean([s["p_think"] for s in st if s])), "lp_gold_mean": float(np.mean([s["lp_gold"] for s in st if s and s.get("lp_gold") is not None]))}
        cl_ = [s for s in cu if s]
        r["cue"] = {"lenient": A5.wilson(int(sum(s["lenient"] for s in cl_)), len(cl_)), "exact": A5.wilson(int(sum(s["exact"] for s in cl_)), len(cl_)),
                    "fail_kinds": {k_: int(sum(s["kind"] == k_ for s in cl_)) for k_ in R20.FAIL_KINDS}}
        cue_by_item = {s["item"]: s["lenient"] for s in cl_}
        sf = [i for i, s in enumerate(st) if s and not s["lenient"] and i in cue_by_item]
        r["cue"]["rescue"] = {"n_state_fail_with_cue": len(sf), "rescued": int(sum(cue_by_item[i] for i in sf)),
                              "share": (float(np.mean([cue_by_item[i] for i in sf])) if sf else None)}
        b_ = [s for s in bn if s]
        r["brname"] = {"lenient": A5.wilson(int(sum(s["lenient"] for s in b_)), len(b_)), "exact": A5.wilson(int(sum(s["exact"] for s in b_)), len(b_)),
                       "fail_kinds": {k_: int(sum(s["kind"] == k_ for s in b_)) for k_ in R20.FAIL_KINDS}}
        for key, (s_, ok_, m_) in (("ab", (s_ab, ok_ab, m_ab)), ("brab", (s_br, ok_br, m_br))):
            have = np.isfinite(s_)
            r[key] = {"acc": A5.wilson(int(ok_[have].sum()), int(have.sum())), "mass": float(np.nanmean(m_)) if have.any() else None,
                      "s_mean": float(np.nanmean(s_)) if have.any() else None,
                      "by_task": {t: float(np.mean(ok_[have & (tasks == t)])) for t in R20.TH_TASKS if (have & (tasks == t)).any()}}
        rem = [d["removed"].get(c, {}).get(sn) for sn in R20.C_SETS]
        rem = [v for v in rem if v is not None]
        r["removed_mean"] = float(np.mean(rem)) if rem else None
        t = d["text"].get(c)
        r["text"] = text_rec(t)
        r["seconds_C"] = float(sum(v for sn, v in d["seconds"].get(c, {}).items() if sn in R20.C_SETS))
        recs[c] = r
    if "clean" in P:
        s0 = P["clean"]["s_ab"]
        sb0 = ab_s("th_brab", "clean")[0]
        lo0 = [s["lodds"] for s in gen_scores("th_state", "clean", "answer", "accept")]
        for c, r in recs.items():
            sa = P[c]["s_ab"]
            hv = np.isfinite(sa) & np.isfinite(s0)
            r["ab"]["retained"] = boot_ci(lambda ix, a=sa[hv], b=s0[hv]: ratio(a[ix], b[ix]), int(hv.sum()))
            sb = ab_s("th_brab", c)[0]
            hb = np.isfinite(sb) & np.isfinite(sb0)
            r["brab"]["retained"] = boot_ci(lambda ix, a=sb[hb], b=sb0[hb]: ratio(a[ix], b[ix]), int(hb.sum())) if hb.sum() else None
            lo1 = [s["lodds"] for s in gen_scores("th_state", c, "answer", "accept")]
            pr = [(x, y) for x, y in zip(lo1, lo0) if x is not None and y is not None]
            r["step0"]["lodds_kept"] = ratio([x for x, _ in pr], [y for _, y in pr]) if pr else None
            cle = P["clean"]["le"]
            okc = cle == 1
            r["state"]["lenient_on_clean_correct"] = float(np.nanmean(P[c]["le"][okc])) if okc.any() else None
    out["C"] = {"n_items": n, "by_task_n": {t: int((tasks == t).sum()) for t in R20.TH_TASKS}, "arms": recs}
    # ---------------------------------------------------------------- text
    a = L.append
    a("")
    a(f"C. Two-step battery: {n} items ({', '.join(f'{t} {int((tasks == t).sum())}' for t in R20.TH_TASKS)}), chat template, thinking disabled, "
      f"up to {R20.STATE_MAX} new tokens. Stated = first content word (lenient rejects 'not X').")
    a("arm                  | flip              | stated exact | lenient [95% CI]     | anywhere | cue len | rescue | A/B acc (kept) | lodds kept | rank1 | "
      "P(nl) | bridge A/B (kept) | bridge name | letters A/B | removed")
    for c, r in recs.items():
        s = r["state"]
        rr = r["ab"].get("retained", {}).get("point") if r["ab"].get("retained") else None
        br = r["brab"].get("retained", {}).get("point") if r["brab"].get("retained") else None
        lk = r["step0"].get("lodds_kept")
        rs = r["cue"]["rescue"]
        a(f"{c:20s} | {flip_s(r)} | {100*s['exact']['p']:5.1f}%       | {100*s['lenient']['p']:5.1f}% "
          f"[{100*s['lenient']['lo']:4.1f}, {100*s['lenient']['hi']:5.1f}] | {100*s['anywhere']:5.1f}%   | {100*r['cue']['lenient']['p']:5.1f}%  | "
          + (f"{rs['rescued']}/{rs['n_state_fail_with_cue']}" if rs["n_state_fail_with_cue"] else "  --  ").ljust(6)
          + f" | {100*r['ab']['acc']['p']:5.1f}% ({(rr if rr is not None else float('nan')):.2f}) | "
          f"{(lk if lk is not None else float('nan')):.2f}       | {(r['step0']['rank1'] or 0):.2f}  | {r['step0']['p_newline']:.3f} | "
          f"{100*(r['brab']['acc']['p'] or 0):5.1f}% ({(br if br is not None else float('nan')):.2f})     | {100*(r['brname']['lenient']['p'] or 0):5.1f}%      | "
          f"{(r['ab']['mass'] or 0):.3f}       | {(r['removed_mean'] or 0):.4f}")
    a("Stated failures by kind (count of failures; lead newline and think shares over all items; mean new tokens; stops eos/done/max)")
    for c, r in recs.items():
        s = r["state"]
        a(f"  {c:20s} " + " ".join(f"{k_} {v}" for k_, v in s["fail_kinds"].items()) + f" | lead newline {s['lead_newline']:.2f}, think {s['had_think']:.2f}, "
          f"new tokens {s['n_new_mean']:.1f}, stops {s['stop']['eos']}/{s['stop']['done']}/{s['stop']['max']}")
    a("Stated lenient by task: " + "; ".join(f"{c} " + ", ".join(f"{t} {v['lenient']:.2f}" for t, v in r["state"]["by_task"].items()) for c, r in recs.items()))
    return recs, P


# ======================================================================================================= D. production vs A/B margin kept
def part_d(d, P, out, L):
    if not P or "clean" not in P:
        return None
    tasks = np.array(d["th_items"]["tasks"])
    res = {}
    for scope, mask in (("twohop", tasks == "twohop"), ("all", np.ones(len(tasks), bool))):
        ix_all = np.flatnonzero(mask)
        if len(ix_all) < 2:
            continue
        for ykey in ("le", "ex"):
            line_arms = [c for c in LINE_ARMS if c in P]
            jp = [c for c in J_POINTS if c in P]

            def pts(ix):
                s0 = P["clean"]["s_ab"][ix]
                o = {}
                for c in line_arms + jp:
                    s = P[c]["s_ab"][ix]
                    hv = np.isfinite(s) & np.isfinite(s0)
                    y = P[c][ykey][ix]
                    o[c] = (ratio(s[hv], s0[hv]) if hv.any() else np.nan, float(np.nanmean(y)) if np.isfinite(y).any() else np.nan)
                return o

            def fit(o):
                xs = np.array([o[c][0] for c in line_arms])
                ys = np.array([o[c][1] for c in line_arms])
                ok = np.isfinite(xs) & np.isfinite(ys)
                if ok.sum() < 2 or np.ptp(xs[ok]) == 0:
                    return np.nan, np.nan
                b, a_ = np.polyfit(xs[ok], ys[ok], 1)
                return a_, b

            p0 = pts(ix_all)
            a0, b0 = fit(p0)
            rng = np.random.default_rng(0)
            bs = {c: [] for c in jp}
            bpt = {c: [] for c in line_arms + jp}
            for _ in range(NB):
                ix = ix_all[rng.integers(0, len(ix_all), len(ix_all))]
                o = pts(ix)
                a_, b_ = fit(o)
                for c in line_arms + jp:
                    bpt[c].append(o[c])
                for c in jp:
                    if np.isfinite(a_) and np.isfinite(o[c][0]):
                        bs[c].append(o[c][1] - (a_ + b_ * o[c][0]))
            xs_line = [p0[c][0] for c in line_arms if np.isfinite(p0[c][0])]
            blk = {"line_arms": line_arms, "intercept": a0, "slope": b0, "n_items": int(len(ix_all)), "points": {}, "j_minus_line": {}}
            for c in line_arms + jp:
                arr = np.array(bpt[c], float)
                q = np.nanquantile(arr, [0.025, 0.975], axis=0) if len(arr) else np.full((2, 2), np.nan)
                blk["points"][c] = {"x": p0[c][0], "y": p0[c][1], "x_lo": float(q[0, 0]), "x_hi": float(q[1, 0]), "y_lo": float(q[0, 1]), "y_hi": float(q[1, 1])}
            for c in jp:
                v = np.array(bs[c], float)
                pt = p0[c][1] - (a0 + b0 * p0[c][0]) if np.isfinite(a0) else np.nan
                lo, hi = (np.quantile(v, [0.025, 0.975]) if v.size else (np.nan, np.nan))
                blk["j_minus_line"][c] = {"point": float(pt), "lo": float(lo), "hi": float(hi), "x": p0[c][0],
                                          "inside_line_range": bool(xs_line and min(xs_line) <= p0[c][0] <= max(xs_line))}
            res[f"{scope}_{'lenient' if ykey == 'le' else 'exact'}"] = blk
    out["D"] = res
    a = L.append
    a("")
    a("D. Production accuracy (stated) against the A/B answer margin kept. Line: least squares through clean, dis k_d 2/4/8 and LL; J minus the "
      "line at J's margin (item bootstrap 95% CI, points and line refitted per resample)")
    for key, blk in res.items():
        a(f"  {key} ({blk['n_items']} items): line y = {blk['intercept']:.3f} + {blk['slope']:.3f} x; points "
          + ", ".join(f"{c} ({p['x']:.2f}, {p['y']:.2f})" for c, p in blk["points"].items()))
        for c, v in blk["j_minus_line"].items():
            a(f"    {c}: {v['point']:+.3f} [{v['lo']:+.3f}, {v['hi']:+.3f}] at margin kept {v['x']:.2f}" + ("" if v["inside_line_range"] else " (outside the line's margin range)"))
    return res


# ======================================================================================================= key answers
def key_answers(out, L):
    B = (out.get("B") or {}).get("arms", {})
    PB = (out.get("B") or {}).get("paired", {})
    D = out.get("D") or {}
    K = {}

    def nm(c):
        return B[c]["name_greedy"]["p"] if c in B else None

    def fl(c):
        t = B.get(c, {}).get("text") if c in B else None
        return t[t["own"]]["flip"] if t else None

    def pr(lab, key="name"):
        v = PB.get(lab, {}).get(key)
        return f"{v['point']:+.3f} [{v['lo']:+.3f}, {v['hi']:+.3f}]" if v and v.get("lo") is not None else "--"

    def f3(x):
        return f"{x:.3f}" if isinstance(x, (int, float)) and x is not None and math.isfinite(x) else "--"

    a = L.append
    a("")
    a("KEY ANSWERS")
    if J_CHAT in B:
        K["q1_chat_mu_whole_band_name"] = {"j_chat": nm(J_CHAT), "j_raw": nm(J_RAW), "run19a_j10": RUN19A_J10_NAME, "clean": nm("clean"),
                                           "j_chat_minus_j_raw": PB.get("J chat - J raw", {}).get("name")}
        a(f"1. Whole band 29-59, chat means: NAME {f3(nm(J_CHAT))} vs raw means {f3(nm(J_RAW))} (Run 19a J10 {RUN19A_J10_NAME:.3f}; clean {f3(nm('clean'))}); "
          f"chat - raw {pr('J chat - J raw')}. Flip (own format) chat {f3(fl(J_CHAT))}, raw {f3(fl(J_RAW))}.")
    if RS in B:
        K["q2_readout_safe"] = {"rs_name": nm(RS), "ll_name": nm(LL), "j_chat_name": nm(J_CHAT), "rs_flip": fl(RS), "ll_flip": fl(LL), "j_chat_flip": fl(J_CHAT),
                                "rs_minus_ll": PB.get("rs - LL", {}).get("name"), "rs_minus_j": PB.get("rs - J chat", {}).get("name"),
                                "rs24_name": nm("rs|24-59|k10|chat"), "rs24_flip": fl("rs|24-59|k10|chat")}
        a(f"2. Readout-safe J (chat, 29-59): NAME {f3(nm(RS))} (flip {f3(fl(RS))}) vs LL {f3(nm(LL))} (flip {f3(fl(LL))}, matched to J chat {f3(fl(J_CHAT))}) "
          f"and J chat {f3(nm(J_CHAT))}; rs - LL {pr('rs - LL')}; rs - J {pr('rs - J chat')}"
          + (f"; rs 24-59 NAME {f3(nm('rs|24-59|k10|chat'))} (flip {f3(fl('rs|24-59|k10|chat'))})" if "rs|24-59|k10|chat" in B else ""))
    rows = []
    for c in ("jin|29-49|k10|chat", "jin|24-49|k10|chat", "jin|16-49|k10|chat", "jin|16-28|k10|chat", "jin|50-59|k10|chat", J_CHAT, J24, J16):
        if c not in B:
            continue
        r = B[c]
        fo = r["fok"]
        rows.append({"arm": c, "name": nm(c), "recog_retained": (r.get("recog") or {}).get("retained", {}).get("point"),
                     "recog_acc": (r.get("recog") or {}).get("acc", {}).get("p"), "prop_retained": (r.get("prop") or {}).get("retained", {}).get("point"),
                     "fok_dprime": fo["dprime_real_vs_madeup"], "p_yes_real": fo["p_yes_real"], "p_yes_unnamed": fo["p_yes_unnamed"], "p_yes_madeup": fo["p_yes_madeup"],
                     "letters_recog": r["ab_mass"].get("recog"), "one_word": r["one_word_share"], "flip": fl(c), "format_ok": r["format_ok"],
                     "fails": r["name_fail"]})
    if rows:
        K["q3_q4_bands"] = rows
        cl = B.get("clean", {})
        a(f"3./4. Bands (chat means). Clean: NAME {f3(nm('clean'))}, RECOG acc {f3((cl.get('recog') or {}).get('acc', {}).get('p'))}, FOK d' "
          f"{f3((cl.get('fok') or {}).get('dprime_real_vs_madeup'))}, P(yes) real {f3((cl.get('fok') or {}).get('p_yes_real'))} made-up "
          f"{f3((cl.get('fok') or {}).get('p_yes_madeup'))}, letters {f3((cl.get('ab_mass') or {}).get('recog'))}")
        for x in rows:
            a(f"   {x['arm']:20s} NAME {f3(x['name'])} | RECOG acc {f3(x['recog_acc'])} kept {f3(x['recog_retained'])} | PROP kept {f3(x['prop_retained'])} | "
              f"FOK d' {f3(x['fok_dprime'])}, P(yes) real {f3(x['p_yes_real'])} unnamed {f3(x['p_yes_unnamed'])} made-up {f3(x['p_yes_madeup'])} | "
              f"letters {f3(x['letters_recog'])}, one-word {f3(x['one_word'])} | flip {f3(x['flip'])} | fails real/frag/empty {x['fails']['real_word']}/"
              f"{x['fails']['fragment']}/{x['fails']['empty']} | format {'ok' if x['format_ok'] else 'BROKEN'}")
    for key in ("twohop_lenient", "all_lenient"):
        blk = D.get(key)
        if not blk:
            continue
        K.setdefault("q5_two_step", {})[key] = {c: v for c, v in blk["j_minus_line"].items()}
        v = blk["j_minus_line"].get(J_CHAT)
        if v:
            a(f"5. Two-step ({key}, {blk['n_items']} items): J chat stated {f3(blk['points'][J_CHAT]['y'])} at A/B margin kept {f3(v['x'])}; the random+LL line "
              f"gives {f3(blk['intercept'] + blk['slope'] * v['x'])} there; J - line {v['point']:+.3f} [{v['lo']:+.3f}, {v['hi']:+.3f}]"
              + ("" if v["inside_line_range"] else " (J's margin is outside the line's range: extrapolated)")
              + "; " + "; ".join(f"{c} {w['point']:+.3f} [{w['lo']:+.3f}, {w['hi']:+.3f}]" for c, w in blk["j_minus_line"].items() if c != J_CHAT))
    out["key_answers"] = K


def main(argv):
    stage = argv[0] if argv and not argv[0].startswith("--") else "run"
    res = Path(_opt(argv, "--res", str(WS / "results" / "lw600")))
    files = _opt(argv, "--files")
    d = load(stage, res, files.split(",") if files else None)
    zp = json.load(open(HERE / "data" / "run15_name_words_zipf.json"))["zipf"]
    out = {"stage": stage, "files": d["files"], "wall_min": d.get("wall_s", 0) / 60, "usd_est": d.get("usd_est"), "skipped": d["skipped"], "ll": d.get("ll"),
           "ll_other": d.get("ll_other"), "means": d.get("means"), "wordfreq": d.get("wordfreq"), "load_s": d.get("load_s")}
    L = []
    a = L.append
    a(f"lw600 Run 20 ({stage}). Qwen3.6-27B. Chat-formatted reset means; naming battery and two-step battery (32-token generation). "
      f"Files {', '.join(d['files'])}; container time {out['wall_min']:.1f} min, est ${(out['usd_est'] or 0):.2f}")
    sp = res / "run20_spend.json"
    if sp.exists():
        s_ = json.load(open(sp))["checks"][-1]
        out["spend"] = s_
        a(f"Modal spend Run 20 (billing, lw600-r20*, {s_.get('utc')}): ${s_.get('run20_usd', float('nan')):.2f}; lw600 total that UTC day ${s_.get('lw600_today_usd', float('nan')):.2f}")
    if d["skipped"]:
        a(f"SKIPPED: {d['skipped']}")
    if d.get("ll"):
        ll = d["ll"]
        a(f"LL k {ll.get('k')} (start {ll.get('k0')}, matched on the {ll.get('match_on')} texts to J10 chat's flip {ll.get('target_flip')}; "
          f"grid {ll.get('grid')})" + (f"; second container's LL: k {d['ll_other'].get('k')}" if d.get("ll_other") and d["ll_other"] is not ll else ""))
    if d.get("means"):
        a(f"Chat vs raw means, relative distance (first, middle, last): {d['means'].get('chat_vs_raw_rel')}")
    if d.get("text_other"):
        diffs = {c: abs(t[t.get("own", "raw")]["flip"] - d["text"][c][t.get("own", "raw")]["flip"]) for c, t in d["text_other"].items() if c in d["text"]}
        a(f"Text flips computed in both containers, max |difference| {max(diffs.values()) if diffs else 0:.2e}")
    part_b(d, zp, out, L)
    _, P = part_c(d, out, L)
    part_d(d, P, out, L)
    key_answers(out, L)
    plot = {"note": "Run 20 two-step plot: x = A/B answer margin kept (mean (z0 - z1)/2 over items, arm / clean), y = stated production accuracy "
                    "(first content word, lenient); series line (clean, dis k_d 2/4/8, LL; least squares) and J (J chat, J raw, J 24-59, mmS raw). "
                    "CIs are item bootstrap 95%. naming: per arm NAME accuracy, retained RECOG and PROP margins, FOK d', flips.",
            "D": out.get("D"), "naming": {c: {"name": r["name_greedy"]["p"], "recog_retained": (r.get("recog") or {}).get("retained", {}).get("point"),
                                              "prop_retained": (r.get("prop") or {}).get("retained", {}).get("point"),
                                              "fok_dprime": r["fok"]["dprime_real_vs_madeup"],
                                              "flip_own": (r["text"] or {}).get((r["text"] or {}).get("own", "raw"), {}).get("flip"),
                                              "flip_own_format": (r["text"] or {}).get("own"), "format_ok": r["format_ok"]}
                                          for c, r in (out.get("B") or {}).get("arms", {}).items()}}
    tag = "run20_smoke" if stage == "smoke" else "run20"
    (res / f"{tag}_summary.txt").write_text("\n".join(L) + "\n")
    (res / f"{tag}_summary.json").write_text(json.dumps(A5.r4(out), indent=1, default=lambda x: x.item() if hasattr(x, "item") else str(x)))
    (res / f"{tag}_plot.json").write_text(json.dumps(A5.r4(plot), indent=1, default=lambda x: x.item() if hasattr(x, "item") else str(x)))
    print("\n".join(L))


if __name__ == "__main__":
    main(sys.argv[1:])
