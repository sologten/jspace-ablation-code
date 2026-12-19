"""lw600 Run 58 analysis: the J++ results beside the J-lens results of the base runs. Pre-registration: LW600_prereg_run58.md. Stdlib + numpy.

usage (from the workspace root):  /usr/bin/python3 experiments/lw600/run58_analyze.py smoke|run [names] [avoid] [swap]
reads   results/lw600/run58_parts/<test>_qwen27_<stage>.json (Run 58, J++ lens) and the base runs' stored results of the same stage
        (run44_parts/qwen27_<stage>.json, run12a_parts/qwen27_<stage>.json or qwen27_smoke_b.json, run45_parts/qwen27_<stage>.json)
writes  results/lw600/run58_<stage>_summary.txt and .json, and beside them what the base runs' own analysis scripts print for the J++ result:
        names  run44_analyze.py <stage> --file <J++ result> --out-prefix results/lw600/run58_names_<stage>_base_summary
        avoid  the J++ result is copied to run12a_parts/qwen27_<stage>_r58jpp.json (a new file), then run12a_analyze.py <stage>_r58jpp, which
               writes results/lw600/run12a_<stage>_r58jpp_summary.{txt,json} (new files)
        swap   run45_analyze.py <stage> --res results/lw600/run58_parts/swap_res --a <J++ result> --out run58_swap_<stage>_base_summary
The base scripts are run as they are, so every score of the J++ result is computed by the code that computed the J-lens score. This script
adds only what the pre-registration of Run 58 defines: PICK on each arm's own lost items (with run44_analyze.item_tables' per-item records),
the three readings with their notes, and the stopping checks of a smoke call. Names has three edited arms: the mean reset (jin 29-59), the
zero reset (jz 28-59) and Run 44's readout-safe reset (rs 29-59: the mean reset that spares every direction close to an intact top-10 next
token's). The last is not a random control (addendum 1 corrects the pre-registration, which called it one). Intervals: item bootstrap, 2000 draws, seed 0, 95% percentile.
"""
from __future__ import annotations

import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True  # leave no .pyc files in the folder
HERE = Path(__file__).resolve().parent
WS = HERE.parents[1]
LW = WS / "results" / "lw600"
P58 = LW / "run58_parts"
PY = "/usr/bin/python3"
JPP_FILE = "qwen3.6-27b/jpp/Salesforce-wikitext/Qwen3.6-27B_jpp_lens.pt"
J, RS, Z = "jin|29-59|k10|chat", "rs|29-59|k10|chat", "jz|28-59|k10|zero"
NB = 2000
L: list = []
OUT: dict = {}


def P(s: str = "") -> None:
    L.append(s)


def load(p: Path):
    return json.loads(p.read_text()) if p.exists() else None


def boot_ci(x, nb: int = NB, seed: int = 0):
    x = np.asarray(x, float)
    if len(x) == 0:
        return None
    rng = np.random.default_rng(seed)
    m = x[rng.integers(0, len(x), (nb, len(x)))].mean(1)
    return [float(x.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def f3(r, nd: int = 3) -> str:
    return "--" if r is None else (f"{r[0]:.{nd}f} [{r[1]:.{nd}f}, {r[2]:.{nd}f}]" if isinstance(r, (list, tuple)) else f"{r:.{nd}f}")


def run_base(cmd: list) -> str:
    r = subprocess.run(cmd, capture_output=True, text=True, cwd=str(WS), env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})
    tail = (r.stderr or "").strip().splitlines()[-3:]
    return "ok" if r.returncode == 0 else f"FAILED (exit {r.returncode}): {' | '.join(tail)[:400]}"


def lens_check(d: dict, name: str) -> bool:
    r = d.get("run58") or {}
    loads = r.get("lens_loads") or []
    ok = bool(loads) and loads[-1].get("file") == JPP_FILE and str(d.get("lens_rev")) == "main"
    P(f"  lens loaded: {loads[-1] if loads else None}; lens_rev {d.get('lens_rev')} -> {'J++ file' if ok else 'NOT THE J++ FILE'}")
    P(f"  in-memory changes: {json.dumps(r.get('changes'))[:500]}")
    P(f"  container: wall {d.get('wall_s', 0) / 60:.1f} min, skipped {d.get('skipped')}, errors {list((d.get('errors') or {}))}, done {d.get('done')}")
    OUT[name]["lens_ok"] = ok
    return ok


# ====================================================================================================================== names
def names(stage: str) -> None:
    OUT["names"] = {}
    f = P58 / f"names_qwen27_{stage}.json"
    d = load(f)
    P(f"== NAMES (base Run 44), stage {stage}")
    if d is None:
        P(f"  no result file {f.name}")
        return
    lens_ok = lens_check(d, "names")
    pre = LW / f"run58_names_{stage}_base_summary"
    P(f"  base analysis (run44_analyze.py, unchanged) on the J++ result: {run_base([PY, str(HERE / 'run44_analyze.py'), stage, '--file', str(f), '--out-prefix', str(pre)])}"
      f" -> {pre.name}.txt")
    spec = importlib.util.spec_from_file_location("run44_analyze_for58", HERE / "run44_analyze.py")
    A44 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(A44)
    b20 = json.loads((LW / "run20_parts" / "qwen27_run_B.json").read_text())
    items = json.loads((HERE / "data" / "anomia_items_v1.json").read_text())["items"]
    keep = sorted(int(i) for i in b20["items"]["keep_items"])
    hd = {int(i): str(w) for i, w in b20["hard"]}
    base = load(LW / "run44_parts" / f"qwen27_{stage}.json")
    res = {}
    rightsJ, rightsB = {}, {}
    for lens, dd in (("J++", d), ("J-lens", base)):
        if dd is None:
            P(f"  {lens}: no stored result of stage {stage}")
            continue
        right, marg, *_ = A44.item_tables(dd, items, keep, hd)
        if lens == "J++":
            rightsJ = right.get("clean") or {}
        else:
            rightsB = right.get("clean") or {}
        T = {}
        for arm, short in ((J, "mean reset 29-59"), (Z, "zero reset 28-59"), (RS, "readout-safe reset"), ("clean", "clean")):
            R = right.get(arm) or {}
            nm = R.get("NAME") or {}
            ids = [i for i in keep if i in nm]
            lost = [i for i in ids if not nm[i]]
            row = {"n": len(ids), "named": int(sum(nm[i] for i in ids)), "lost": len(lost)}
            for rd in ("RECOG", "LETTER4", "WRITE2", "WRITE4", "VERIFY"):
                rr = R.get(rd) or {}
                li = [i for i in lost if i in rr]
                ai = [i for i in ids if i in rr]
                row[rd + "_lost"] = boot_ci([float(rr[i]) for i in li])
                row[rd + "_lost_n"] = [int(sum(rr[i] for i in li)), len(li)]
                row[rd + "_all"] = boot_ci([float(rr[i]) for i in ai])
                row[rd + "_all_n"] = [int(sum(rr[i] for i in ai)), len(ai)]
            row["name_vec"] = {i: bool(nm[i]) for i in ids}
            m, m0 = (marg.get(arm) or {}).get("RECOG") or {}, (marg.get("clean") or {}).get("RECOG") or {}
            mi = [i for i in ids if i in m and i in m0]
            row["recog_margin_kept_all"] = float(np.mean([m[i] for i in mi]) / np.mean([m0[i] for i in mi])) if mi else None
            ml = [i for i in lost if i in m and i in m0]
            row["recog_margin_kept_lost"] = float(np.mean([m[i] for i in ml]) / np.mean([m0[i] for i in ml])) if ml else None
            row["removed"] = (dd.get("removed") or {}).get(arm, {}).get("a_name") if isinstance((dd.get("removed") or {}).get(arm), dict) else None
            tx = ((dd.get("text") or {}).get(arm) or {})
            tx = tx.get("chat") or tx.get("chat_sub") or {}
            row["text"] = {k: tx.get(k) for k in ("flip", "kl", "removed")} if tx else None
            T[arm] = row
        res[lens] = T
        P(f"  {lens} ({'lens_rev ' + str(dd.get('lens_rev'))}), items {len(keep)} kept")
        P("    arm               | named of n | lost | PICK of lost (two letters, both orders) | four letters, lost | written choice of 2, lost | of 4, lost | check, lost"
          " | pick of all | margin kept (lost) | norm removed | text flip, KL")
        for arm, short in ((J, "mean reset 29-59"), (Z, "zero reset 28-59"), (RS, "readout-safe reset"), ("clean", "clean")):
            r = T[arm]
            tx = r["text"] or {}
            P(f"    {short:18s} | {r['named']}/{r['n']} | {r['lost']} | {r['RECOG_lost_n'][0]}/{r['RECOG_lost_n'][1]} {f3(r['RECOG_lost'])} | "
              f"{r['LETTER4_lost_n'][0]}/{r['LETTER4_lost_n'][1]} | {r['WRITE2_lost_n'][0]}/{r['WRITE2_lost_n'][1]} | {r['WRITE4_lost_n'][0]}/{r['WRITE4_lost_n'][1]} | "
              f"{r['VERIFY_lost_n'][0]}/{r['VERIFY_lost_n'][1]} | {r['RECOG_all_n'][0]}/{r['RECOG_all_n'][1]} | "
              f"{'--' if r['recog_margin_kept_lost'] is None else format(r['recog_margin_kept_lost'], '.2f')} | "
              f"{'--' if r['removed'] is None else format(r['removed'], '.4f')} | "
              f"{'--' if not tx or tx.get('flip') is None else format(tx['flip'], '.3f') + ', ' + format(tx['kl'], '.3f')}")
    if "J++" in res:
        T = res["J++"]
        labels = {}
        for arm, short in ((J, "mean reset"), (Z, "zero reset")):
            r = T[arm]
            pick = r["RECOG_lost"][0] if r["RECOG_lost"] else None
            lab = "NO LOST ITEMS" if pick is None else ("PICKS SURVIVE" if pick >= 0.90 else "PICKS PARTLY LOST" if pick >= 0.60 else "PICKS LOST")
            notes = []
            if r["lost"] < 40:
                notes.append("LITTLE DAMAGE")
            ctl = T[RS]["RECOG_all"][0] if T[RS]["RECOG_all"] else None
            # Addendum 1 (LW600_prereg_run58_addendum1.md): the third arm is Run 44's readout-safe reset, not a random control, so the
            # note CONTROL DAMAGED of the pre-registration cannot be computed and is withdrawn. Its share is printed with no label.
            labels[short] = {"label": lab, "notes": notes, "pick": r["RECOG_lost"], "lost": r["lost"], "named": r["named"], "n": r["n"], "readout_safe_pick_all": ctl}
            P(f"  READING, J++ {short}: {lab}{(' (' + ', '.join(notes) + ')') if notes else ''}. PICK {f3(r['RECOG_lost'])} of {r['lost']} lost"
              f" (named {r['named']} of {r['n']}); the readout-safe reset picks {f3(ctl) if ctl is not None else '--'} of all (no label, addendum 1)")
        OUT["names"]["readings"] = labels
        if "J-lens" in res:
            for arm, short in ((J, "mean reset"), (Z, "zero reset")):
                a, b = res["J-lens"][arm]["name_vec"], T[arm]["name_vec"]
                ids = [i for i in keep if i in a and i in b]
                diff = boot_ci([float(a[i]) - float(b[i]) for i in ids])
                both = sum(1 for i in ids if a[i] and b[i])
                P(f"  NAME, {short}, J-lens minus J++ on the same {len(ids)} items: {f3(diff)}; named under both {both}, J-lens only "
                  f"{sum(1 for i in ids if a[i] and not b[i])}, J++ only {sum(1 for i in ids if b[i] and not a[i])}, neither {sum(1 for i in ids if not a[i] and not b[i])}")
                OUT["names"].setdefault("name_jlens_minus_jpp", {})[short] = diff
            # the clean model does not depend on the lens: compare the two clean records row by row
            ca, cb = base["anomia"], d["anomia"]
            chk = {}
            for sn, key, num in (("a_name", "text", "margin"), ("a_recog", "top", "z"), ("w2", "text", "margin"), ("w2h", "text", "margin"), ("w4", "text", "margin"),
                                 ("l4", "top", None), ("ver", "top", "y")):
                x, y = (ca.get(sn) or {}).get("conds", {}).get("clean") or {}, (cb.get(sn) or {}).get("conds", {}).get("clean") or {}
                rows = sorted(set(x) & set(y), key=int)
                if not rows:
                    continue
                nd = sum(1 for k in rows if x[k].get(key) != y[k].get(key))
                mx = max([abs(float(x[k][num]) - float(y[k][num])) for k in rows if num and num in x[k] and num in y[k]] or [0.0])
                chk[sn] = [nd, len(rows), ca[sn]["rows"] == cb[sn]["rows"], round(mx, 4)]
            P(f"  clean model against the J-lens run's clean records, {{reader: [rows whose answer differs, rows, same row list, largest |difference| in the margin]}}: {chk}")
            OUT["names"]["clean_vs_base"] = chk
            tot_d, tot_n = sum(v[0] for v in chk.values()), sum(v[1] for v in chk.values())
            OUT["names"]["clean_ok"] = tot_n > 0 and tot_d <= tot_n / 12 and all(v[2] for v in chk.values())
            cr = {rd: [sum(1 for i in keep if i in (rightsJ.get(rd) or {}) and i in (rightsB.get(rd) or {}) and rightsJ[rd][i] != rightsB[rd][i]),
                       sum(1 for i in keep if i in (rightsJ.get(rd) or {}) and i in (rightsB.get(rd) or {}))] for rd in ("NAME", "RECOG", "WRITE2", "WRITE4", "LETTER4", "VERIFY")}
            P(f"  clean model, scored items that differ between the two calls {{reader: [differ, items]}}: {cr}")
            OUT["names"]["clean_scored_vs_base"] = cr
            rem_a, rem_b = res["J-lens"][J]["removed"], T[J]["removed"]
            OUT["names"]["removed_ok"] = bool(rem_b) and rem_b > 0 and rem_a != rem_b
            P(f"  norm removed by the mean reset: J-lens {rem_a}, J++ {rem_b}")
        OUT["names"]["tables"] = {lens: {arm: {k: v for k, v in r.items() if k != "name_vec"} for arm, r in T_.items()} for lens, T_ in res.items()}
    OUT["names"]["no_errors"] = not d.get("skipped") and not (d.get("errors") or {}) and bool(d.get("done", True))
    P(f"  STOPPING CHECKS (smoke): no error or skip {OUT['names']['no_errors']}; J++ lens {lens_ok}; clean equals the base call "
      f"{OUT['names'].get('clean_ok')}; norm removed above zero and not the J-lens value {OUT['names'].get('removed_ok')}")
    P("")


# ====================================================================================================================== avoid
def avoid(stage: str) -> None:
    OUT["avoid"] = {}
    f = P58 / f"avoid_qwen27_{stage}.json"
    d = load(f)
    P(f"== AVOID (base Run 12a), stage {stage}")
    if d is None:
        P(f"  no result file {f.name}")
        return
    lens_ok = lens_check(d, "avoid")
    stage58 = f"{stage}_r58jpp"
    dst = LW / "run12a_parts" / f"qwen27_{stage58}.json"
    if not dst.exists() or dst.read_bytes() != f.read_bytes():  # dst is a file of Run 58, never one of the base run's
        shutil.copyfile(f, dst)
    P(f"  base analysis (run12a_analyze.py, unchanged) on the J++ result: {run_base([PY, str(HERE / 'run12a_analyze.py'), stage58])} -> run12a_{stage58}_summary.txt")
    sj = load(LW / f"run12a_{stage58}_summary.json")
    base_stage = stage if (LW / f"run12a_{stage}_summary.json").exists() else ("smoke_b" if stage == "smoke" else stage)
    sb = load(LW / f"run12a_{base_stage}_summary.json")
    db = load(LW / "run12a_parts" / f"qwen27_{base_stage}.json")
    if sj is None:
        P("  no J++ summary was written")
        return
    P(f"  kept: J++ {sj.get('n_kept')} of {sj.get('n_candidates')}; J-lens ({base_stage}) {None if sb is None else sb.get('n_kept')} of {None if sb is None else sb.get('n_candidates')}")
    ts_j, ts_b = (sj.get("checks") or {}).get("token_set_size"), None if sb is None else (sb.get("checks") or {}).get("token_set_size")
    P(f"  size of the concept's token set: J++ {ts_j}; J-lens {ts_b}")
    P("    arm            | J-lens: P incl, P excl, fold | J++: P incl, P excl, fold | J++ norm removed")
    for arm, a in (sj.get("arms") or {}).items():
        b = ((sb or {}).get("arms") or {}).get(arm) or {}
        g = lambda x, k: "--" if not x or k not in x else f"{x[k][0]:.3f}"
        P(f"    {a.get('label', arm):14s} | {g(b, 'incl_p')}, {g(b, 'excl_p')}, {g(b, 'fold_excl_p')} | {g(a, 'incl_p')}, {g(a, 'excl_p')}, {g(a, 'fold_excl_p')} | "
          f"{a.get('removed_all')}")
    P("    own vectors against another concept's (vs_control): dP_excl | dP_incl | ratio of excl P")
    rd = {}
    for arm in ("tgt|29-39|mean", "tgt|29-39|zero", "tgt|50-59|mean", "jin|29-39"):
        a = (sj.get("arms") or {}).get(arm) or {}
        b = ((sb or {}).get("arms") or {}).get(arm) or {}
        if "d_excl_vs_ctl" in a:
            P(f"    {a.get('label', arm):14s} J++    {f3(a['d_excl_vs_ctl'], 4)} | {f3(a['d_incl_vs_ctl'])} | {f3(a['ratio_excl_vs_ctl'], 2)}   (control {a.get('vs_control')})")
        if "d_excl_vs_ctl" in b:
            P(f"    {b.get('label', arm):14s} J-lens {f3(b['d_excl_vs_ctl'], 4)} | {f3(b['d_incl_vs_ctl'])} | {f3(b['ratio_excl_vs_ctl'], 2)}")
        rd[arm] = {"jpp": {k: a.get(k) for k in ("d_excl_vs_ctl", "d_incl_vs_ctl", "ratio_excl_vs_ctl")}, "jlens": {k: b.get(k) for k in ("d_excl_vs_ctl", "d_incl_vs_ctl", "ratio_excl_vs_ctl")}}
    OUT["avoid"]["contrasts"] = rd
    a = (sj.get("arms") or {}).get("tgt|29-39|mean") or {}
    if "d_excl_vs_ctl" in a:
        de, di = a["d_excl_vs_ctl"], a["d_incl_vs_ctl"]
        lab = "THE RISE REPEATS ON J++" if de[1] > 0 else ("REVERSED" if de[2] < 0 else "NO RISE")
        nam = "NAMING SPARED" if di[1] > -0.05 else "NAMING COSTS"
        notes = []
        if ts_j and ts_b and ts_b.get("median") and (ts_j["median"] > 2 * ts_b["median"] or ts_j["median"] < ts_b["median"] / 2):
            notes.append("SET SIZE DIFFERS")
        OUT["avoid"]["reading"] = {"rise": lab, "naming": nam, "notes": notes, "d_excl": de, "d_incl": di}
        P(f"  READING, J++ (own vectors, mean reset, layers 29 to 39): {lab}; {nam}{(' (' + ', '.join(notes) + ')') if notes else ''}. dP_excl {f3(de, 4)}, dP_incl {f3(di)}")
        P(f"  the paper's dissociation (rise with naming spared) on J++: {'REPEATED' if lab.startswith('THE RISE') and nam == 'NAMING SPARED' else 'NOT REPEATED'}")
    if db is not None:
        ca, cb = (db.get("conds") or {}).get("clean") or {}, (d.get("conds") or {}).get("clean") or {}
        nd, n, mx = 0, 0, 0.0
        for kind in ("incl", "excl"):
            x, y = ca.get(kind) or {}, cb.get(kind) or {}
            for k in sorted(set(x) & set(y)):
                n += 1
                mx = max(mx, abs(float(x[k]["p"]) - float(y[k]["p"])))
                nd += int(abs(float(x[k]["p"]) - float(y[k]["p"])) > 0.02 or x[k].get("top") != y[k].get("top"))
        OUT["avoid"]["clean_vs_base"] = [nd, n, mx, d.get("kept") == db.get("kept")]
        OUT["avoid"]["clean_ok"] = n > 0 and nd <= n / 12
        P(f"  clean model against the J-lens run's ({base_stage}) clean records: {nd} of {n} prompts differ (top token or P by more than 0.02), largest |dP| {mx:.4f}; "
          f"same kept list {d.get('kept') == db.get('kept')}")
        ra = ((db.get("removed") or {}).get("tgt|29-39|mean") or {})
        rb = ((d.get("removed") or {}).get("tgt|29-39|mean") or {})
        OUT["avoid"]["removed_ok"] = bool(rb) and (rb.get("all") or 0) > 0 and rb.get("all") != ra.get("all")
        P(f"  norm removed, own vectors, mean reset, early: J-lens {ra.get('all')}, J++ {rb.get('all')}")
    OUT["avoid"]["no_errors"] = not d.get("skipped") and not (d.get("errors") or {})
    P(f"  STOPPING CHECKS (smoke): no error or skip {OUT['avoid']['no_errors']}; J++ lens {lens_ok}; clean equals the base call {OUT['avoid'].get('clean_ok')}; "
      f"norm removed above zero and not the J-lens value {OUT['avoid'].get('removed_ok')}")
    P("")


# ====================================================================================================================== swap
def _leaves(o, pre=""):
    if isinstance(o, dict):
        for k, v in o.items():
            yield from _leaves(v, f"{pre}/{k}")
    elif isinstance(o, list):
        for i, v in enumerate(o):
            yield from _leaves(v, f"{pre}/{i}")
    elif isinstance(o, str):
        yield pre, o


def swap(stage: str) -> None:
    OUT["swap"] = {}
    f = P58 / f"swap_qwen27_{stage}.json"
    d = load(f)
    P(f"== SWAP (base Run 45), stage {stage}")
    if d is None:
        P(f"  no result file {f.name}")
        return
    lens_ok = lens_check(d, "swap")
    res_dir = P58 / "swap_res"
    res_dir.mkdir(parents=True, exist_ok=True)
    stem = f"run58_swap_{stage}_base_summary"
    P(f"  base analysis (run45_analyze.py, unchanged) on the J++ result: "
      f"{run_base([PY, str(HERE / 'run45_analyze.py'), stage, '--res', str(res_dir), '--a', str(f), '--out', stem])} -> run58_parts/swap_res/{stem}.txt")
    sj = load(res_dir / f"{stem}.json")
    sb = load(LW / ("run45_summary.json" if stage == "run" else f"run45_{stage}_summary.json"))
    db = load(LW / "run45_parts" / f"qwen27_{stage}.json")
    if sj is None:
        P("  no J++ summary was written")
        return
    P(f"  mechanical checks of Run 45's analysis on the J++ result: { {k: (v.get('ok') if isinstance(v, dict) else v) for k, v in (sj.get('mech') or {}).items()} }"
      f" (the anchor against Run 43's stored codes is expected to fail under another lens)")
    cl = ((sj.get("mech") or {}).get("clamp") or {})
    P(f"  clamp error by arm: {cl.get('by_arm')}; guard: {json.dumps(sj.get('guard'))[:300]}")
    for arm in ("IX|WS", "IXS|WS", "IX|EARLY", "IX|LATE"):
        ta, tb = (sj.get("table") or {}).get(arm) or {}, ((sb or {}).get("table") or {}).get(arm) or {}
        for lens, t in (("J++", ta), ("J-lens", tb)):
            if not t:
                continue
            an = t.get("anchors") or {}
            pd_, pn = (t.get("PROP") or {}).get("D") or {}, (t.get("PROP") or {}).get("N") or {}
            g = lambda x: "--" if not x else f"{x['point']:.2f} [{x['lo']:.2f}, {x['hi']:.2f}] (n {x.get('n_items', x.get('n_units'))})"
            P(f"    {arm:8s} {lens:6s} writes a fact (prod1|D) {g(an.get('prod1|D'))}; names (br|D) {g(an.get('br|D'))}; first letter (let|D) {g(an.get('let|D'))}; "
              f"yes or no on the answer (yn|D) {g(an.get('yn|D'))}; PROP D F {g(pd_.get('F'))}; PROP N F {g(pn.get('F'))}")
    t = (sj.get("table") or {}).get("IX|WS") or {}
    w = ((t.get("anchors") or {}).get("prod1|D") or {}).get("point")
    j = ((((t.get("PROP") or {}).get("D") or {}).get("F")) or {}).get("point")
    if w is not None and j is not None:
        gap = w - j
        lab = "THE SPLIT HOLDS ON J++" if gap >= 0.40 else ("THE SPLIT NARROWS" if gap >= 0.15 else "NO SPLIT")
        notes = ["WEAK EXCHANGE"] if w < 0.50 else []
        OUT["swap"]["reading"] = {"label": lab, "notes": notes, "write": w, "judge": j, "gap": gap}
        P(f"  READING, J++ (IX|WS): {lab}{(' (' + ', '.join(notes) + ')') if notes else ''}. WRITE {w:.3f}, JUDGE {j:.3f}, difference {gap:.3f}")
    rdj, rdb = sj.get("readings") or {}, (sb or {}).get("readings") or {}
    lab45 = lambda r: {"reading1_D": (r.get("reading1") or {}).get("D"), "reading1_N": (r.get("reading1") or {}).get("N"), "reading2": (r.get("reading2") or {}).get("label"),
                       "reading3": (r.get("reading3") or {}).get("label"), "reading4": (r.get("reading4") or {}).get("label")}
    P(f"  Run 45's own readings on the J++ result: {lab45(rdj)}")
    P(f"  Run 45's own readings on the J-lens result: {lab45(rdb)}")
    OUT["swap"]["run45_readings"] = {"jpp": lab45(rdj), "jlens": lab45(rdb)}
    if db is not None:
        la, lb = dict(_leaves({"c1": db.get("clean1"), "c2": db.get("clean2")})), dict(_leaves({"c1": d.get("clean1"), "c2": d.get("clean2")}))
        keys = sorted(set(la) & set(lb))
        nd = sum(1 for k in keys if la[k] != lb[k])
        OUT["swap"]["clean_vs_base"] = [nd, len(keys), len(la), len(lb)]
        OUT["swap"]["clean_ok"] = len(keys) > 0 and nd <= len(keys) / 12
        P(f"  clean passes against the J-lens run's (text and code leaves of clean1 and clean2): {nd} of {len(keys)} differ (leaves {len(la)} and {len(lb)})")
        def rr(e):
            return {arm: round(float(np.mean([v["rr"] for v in per.values() if isinstance(v, dict) and "rr" in v])), 5) for arm, per in (e or {}).items() if per}

        ea, eb = rr(db.get("eff")), rr(d.get("eff"))
        OUT["swap"]["edit_size"] = {"jlens": ea, "jpp": eb}
        OUT["swap"]["removed_ok"] = bool(eb) and all(v > 0 for v in eb.values()) and ea != eb
        P(f"  size of the edit (mean over items of the relative change of the residual) by arm: J-lens {ea}; J++ {eb}")
    OUT["swap"]["clamp_ok"] = bool(cl.get("ok")) and all(float(v) < 1e-4 for v in (cl.get("by_arm") or {"x": 1.0}).values())
    OUT["swap"]["a1_identity_ok"] = bool(((sj.get("mech") or {}).get("a1_identity") or {}).get("ok"))
    OUT["swap"]["positions_ok"] = bool(((sj.get("mech") or {}).get("ixs_slot_only") or {}).get("ok")) and not ((sj.get("mech") or {}).get("setN") or {}).get("bad")
    OUT["swap"]["no_errors"] = not d.get("skipped") and not (d.get("errors") or {})
    P(f"  STOPPING CHECKS (smoke): no error or skip {OUT['swap']['no_errors']}; J++ lens {lens_ok}; clean equals the base call {OUT['swap'].get('clean_ok')}; "
      f"edit size differs from the J-lens call {OUT['swap'].get('removed_ok')}; clamp error under 1e-4 {OUT['swap']['clamp_ok']}; position checks {OUT['swap']['positions_ok']}; identity check {OUT['swap']['a1_identity_ok']}")
    P("")


def main(argv) -> None:
    stage = argv[0] if argv else "run"
    tests = [a for a in argv[1:] if a in ("names", "avoid", "swap")] or ["names", "avoid", "swap"]
    P(f"lw600 Run 58 ({stage}): the J++ lens beside the J-lens of the base runs. Readings are LW600_prereg_run58.md's.")
    P("")
    for t in tests:
        try:
            {"names": names, "avoid": avoid, "swap": swap}[t](stage)
        except Exception as e:  # noqa: BLE001
            import traceback

            P(f"  {t}: analysis failed: {e!r}")
            P(traceback.format_exc()[-1500:])
            P("")
    suffix = "" if len(tests) == 3 else "_" + "_".join(tests)
    (LW / f"run58_{stage}_summary{suffix}.txt").write_text("\n".join(L) + "\n")
    (LW / f"run58_{stage}_summary{suffix}.json").write_text(json.dumps(OUT, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    print("\n".join(L))


if __name__ == "__main__":
    main(sys.argv[1:])
