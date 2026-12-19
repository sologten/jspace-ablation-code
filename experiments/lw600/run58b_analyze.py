"""lw600 Run 58b analysis: the two-step answers of Run 53c on the J++ lens, beside the stored J-lens call. Pre-registration:
LW600_prereg_run58_addendum2.md. Stdlib + numpy.

usage (from the workspace root):  /usr/bin/python3 experiments/lw600/run58b_analyze.py smoke|run [--file F] [--base F] [--out-prefix P]
reads   results/lw600/run58b_parts/twostep_qwen27_<stage>.json (J++; --file) and the stored J-lens call (--base):
        smoke  results/lw600/run53b_parts/qwen27_smoke_r53b.json     run  results/lw600/run53c_parts/qwen27_run_r53c.json
        experiments/lw600/data/run52b_forms_v2.json (the accepted forms)
writes  results/lw600/run58b_<stage>_summary.txt and .json (--out-prefix replaces results/lw600/run58b_<stage>_summary)
Definitions are Run 53's and come from run53_analyze.py by import (model_view, ch_index, said8, m_score, strict):
  K        kept items: a CH2 row exists, the clean model writes an accepted form in its eight tokens, and its summed choice margin is above 0
  WRITTEN  items of K with an accepted form in the eight written tokens under the arm (SAID8)
  PICK     items of K where the right letter leads in both orders under the arm (strict)
  LOST     items of K not WRITTEN under the arm; PICK OF LOST the share of them that are PICKED
Reading for the mean reset (and, beside it, the zero reset): PICKS SURVIVE >= 0.90, PICKS PARTLY LOST 0.60 to under 0.90, PICKS LOST under 0.60.
Notes: LITTLE DAMAGE (fewer than 20 LOST), CONTROL DAMAGED (the random control PICKS under 0.85 of K), LETTERS LOST (median P(A) + P(B) on K
under the mean reset under 0.3). Intervals: items resampled, 2000 draws, seed 0, 95% percentile.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True  # leave no .pyc files in the folder
HERE = Path(__file__).resolve().parent
WS = HERE.parents[1]
LW = WS / "results" / "lw600"
JPP_FILE = "qwen3.6-27b/jpp/Salesforce-wikitext/Qwen3.6-27B_jpp_lens.pt"
CONDS = [("clean", "intact"), ("HEAVY|rand_raw", "random control"), ("HEAVY|L0mean", "mean reset"), ("HEAVY|L0zero", "zero reset")]
NB = 2000
L: list = []


def P(s: str = "") -> None:
    L.append(s)


def _opt(argv, name, default=None):
    return argv[argv.index(name) + 1] if name in argv else default


def boot(x, nb: int = NB, seed: int = 0):
    x = np.asarray(x, float)
    if len(x) == 0:
        return None
    rng = np.random.default_rng(seed)
    m = x[rng.integers(0, len(x), (nb, len(x)))].mean(1)
    return [float(x.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def f3(r) -> str:
    return "--" if r is None else f"{r[0]:.3f} [{r[1]:.3f}, {r[2]:.3f}]"


def view(r: dict, A, forms: dict) -> dict:
    """per call: the kept items K and, per condition, per-item WRITTEN, FIRST, PICK (strict), pick by margin and letter mass"""
    R, rows = A.model_view(r, forms)
    C = R["conds"]
    n = len(rows)
    chx = A.ch_index(R, "CH2")
    j2i = {x["j"]: x["i"] for x in rows}
    jid = {x["j"]: x["id"] for x in rows}
    out = {"R": R, "n_rows": n, "n_ch2": len(chx), "conds": {}, "id": jid}
    for c in C:
        if "W2_8" not in C[c] or "CH2" not in C[c]:
            continue
        o = C[c]["CH2"]
        said = {x["j"]: A.said8(C[c]["W2_8"]["gen_text"][x["i"]], x["forms"] or []) for x in rows}
        out["conds"][c] = {
            "said": said,
            "first": {x["j"]: int(C[c]["W2"]["vals"][x["i"]]) for x in rows},
            "m": {j: A.m_score(o["lA"][k], o["lB"][k]) for j, k in chx.items()},
            "strict": {j: A.strict(o["lA"][k], o["lB"][k]) for j, k in chx.items()},
            "mass": {j: [o["pA"][k][q] + o["pB"][k][q] for q in (0, 1)] for j, k in chx.items()},
            "top": {j: o["top"][k] for j, k in chx.items()},
            "pred": {x["j"]: C[c]["W2"]["pred"][x["i"]] for x in rows},
            "removed": C[c]["W2"].get("removed_old"),
            "text": {x["j"]: C[c]["W2_8"]["gen_text"][x["i"]] for x in rows},
        }
    cl = out["conds"].get("clean")
    out["K"] = [] if cl is None else [x["j"] for x in rows if x["j"] in cl["m"] and cl["said"][x["j"]] == 1 and cl["m"][x["j"]] is not None and cl["m"][x["j"]] > 0]
    return out


def table(V: dict, lens: str) -> dict:
    K = V["K"]
    T = {}
    P(f"  {lens}: two-step rows {V['n_rows']}, with a checked wrong option {V['n_ch2']}, kept items K {len(K)}")
    P("    arm            | WRITTEN | first token | PICK (both orders) | pick by margin | LOST | PICK OF LOST | letter mass, median | norm removed")
    for c, short in CONDS:
        v = V["conds"].get(c)
        if v is None:
            P(f"    {short:14s} | not run")
            continue
        lost = [j for j in K if not v["said"][j]]
        pol = boot([float(v["strict"][j]) for j in lost])
        mass = float(np.median([x for j in K for x in v["mass"][j]])) if K else None
        T[c] = {"written": int(sum(v["said"][j] for j in K)), "first": int(sum(v["first"][j] for j in K)), "pick": int(sum(v["strict"][j] for j in K)),
                "pick_margin": int(sum(int(v["m"][j] > 0) for j in K)), "lost": len(lost), "pick_of_lost_n": int(sum(v["strict"][j] for j in lost)),
                "pick_of_lost": pol, "mass": mass, "removed": v["removed"], "n": len(K)}
        t = T[c]
        P(f"    {short:14s} | {t['written']}/{t['n']} | {t['first']} | {t['pick']} | {t['pick_margin']} | {t['lost']} | {t['pick_of_lost_n']}/{t['lost']} {f3(pol)} | "
          f"{'--' if mass is None else format(mass, '.3f')} | {'--' if t['removed'] is None else format(t['removed'], '.4f')}")
    return T


def main(argv) -> None:
    stage = argv[0] if argv and not argv[0].startswith("--") else "run"
    f = Path(_opt(argv, "--file", str(LW / "run58b_parts" / f"twostep_qwen27_{stage}.json")))
    fb = Path(_opt(argv, "--base", str(LW / ("run53b_parts/qwen27_smoke_r53b.json" if stage == "smoke" else "run53c_parts/qwen27_run_r53c.json"))))
    pre = _opt(argv, "--out-prefix", str(LW / f"run58b_{stage}_summary"))
    spec = importlib.util.spec_from_file_location("run53_analyze_for58b", HERE / "run53_analyze.py")
    A = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(A)
    forms = json.loads((HERE / "data" / "run52b_forms_v2.json").read_text())["items"]
    d, b = json.loads(f.read_text()), json.loads(fb.read_text())
    OUT: dict = {"stage": stage, "file": str(f), "base": str(fb)}
    P(f"lw600 Run 58b ({stage}): the two-step answers of Run 53c on the J++ lens, beside the stored J-lens call. Readings are LW600_prereg_run58_addendum2.md's.")
    r58 = d.get("run58b") or {}
    loads = r58.get("lens_loads") or []
    lens_ok = bool(loads) and loads[-1].get("file") == JPP_FILE and str(d.get("lens_rev")) == "main"
    R = d["r53"]
    errs = list((d.get("errors") or {})) + list((R.get("errors") or {}))
    skipped = list(d.get("skipped") or []) + list(R.get("skipped") or [])
    P(f"  lens loaded: {loads[-1] if loads else None}; lens_rev {d.get('lens_rev')} -> {'J++ file' if lens_ok else 'NOT THE J++ FILE'}")
    P(f"  in-memory changes: {json.dumps(r58.get('changes'))[:500]}")
    P(f"  container: wall {d.get('wall_s', 0) / 60:.1f} min, conditions {R.get('order')}, skipped {skipped}, errors {errs}, done {d.get('done')}")
    VJ, VB = view(d, A, forms), view(b, A, forms)
    TJ, TB = table(VJ, "J++"), table(VB, "J-lens (stored)")
    OUT["jpp"], OUT["jlens"] = TJ, TB
    # readings
    ctl = TJ.get("HEAVY|rand_raw")
    OUT["readings"] = {}
    for c, short in (("HEAVY|L0mean", "mean reset"), ("HEAVY|L0zero", "zero reset")):
        t = TJ.get(c)
        if t is None:
            continue
        pol = t["pick_of_lost"][0] if t["pick_of_lost"] else None
        lab = "NO LOST ITEMS" if pol is None else ("PICKS SURVIVE" if pol >= 0.90 else "PICKS PARTLY LOST" if pol >= 0.60 else "PICKS LOST")
        notes = []
        if t["lost"] < 20:
            notes.append("LITTLE DAMAGE")
        if ctl is not None and ctl["n"] and ctl["pick"] / ctl["n"] < 0.85:
            notes.append("CONTROL DAMAGED")
        mm = (TJ.get("HEAVY|L0mean") or {}).get("mass")
        if mm is not None and mm < 0.3:
            notes.append("LETTERS LOST")
        OUT["readings"][short] = {"label": lab, "notes": notes, **{k: t[k] for k in ("written", "pick", "lost", "pick_of_lost_n", "pick_of_lost", "n")}}
        P(f"  READING, J++ {short}: {lab}{(' (' + ', '.join(notes) + ')') if notes else ''}. WRITTEN {t['written']} of {t['n']}, PICK {t['pick']}, "
          f"PICK OF LOST {t['pick_of_lost_n']} of {t['lost']} {f3(t['pick_of_lost'])}")
    # paired, on the items kept by both calls (matched by item id)
    idJ = {VJ["id"][j]: j for j in VJ["K"]}
    idB = {VB["id"][j]: j for j in VB["K"]}
    both = sorted(set(idJ) & set(idB))
    P(f"  items kept by both calls {len(both)} (J++ {len(idJ)}, J-lens {len(idB)})")
    OUT["paired"] = {"n_both": len(both)}
    for c, short in CONDS:
        a, v = VB["conds"].get(c), VJ["conds"].get(c)
        if a is None or v is None:
            continue
        dw = boot([float(a["said"][idB[i]]) - float(v["said"][idJ[i]]) for i in both])
        dp = boot([float(a["strict"][idB[i]]) - float(v["strict"][idJ[i]]) for i in both])
        nw = sum(1 for i in both if a["said"][idB[i]] != v["said"][idJ[i]])
        npk = sum(1 for i in both if a["strict"][idB[i]] != v["strict"][idJ[i]])
        nt = sum(1 for i in both if a["text"][idB[i]] != v["text"][idJ[i]])
        OUT["paired"][c] = {"written_jlens_minus_jpp": dw, "pick_jlens_minus_jpp": dp, "written_differ": nw, "pick_differ": npk, "text_differ": nt}
        P(f"    {short:14s} J-lens minus J++: WRITTEN {f3(dw)}, PICK {f3(dp)}; items whose WRITTEN differs {nw}, PICK differs {npk}, eight tokens differ {nt}")
    # the harness's second pass of the mean reset in a shuffled batch layout
    es = R.get("end_shuffle")
    if isinstance(es, dict) and es.get("vals") is not None:
        mv = (R["conds"].get(f"{es.get('band')}|{es.get('arm')}") or {}).get("W2", {}).get("vals")
        nd = None if mv is None or len(mv) != len(es["vals"]) else sum(1 for x, y in zip(mv, es["vals"]) if x != y)
        OUT["end_shuffle"] = {"band": es.get("band"), "arm": es.get("arm"), "acc": es.get("acc"), "first_layout_acc": None if mv is None else float(np.mean(mv)),
                              "first_token_differs": nd, "rows": len(es["vals"])}
        P(f"  second pass of {es.get('band')}|{es.get('arm')} in a shuffled batch layout (first token, all rows): {es.get('acc'):.3f} against "
          f"{'--' if mv is None else format(float(np.mean(mv)), '.3f')} in the layout of record; rows whose first-token result differs {nd} of {len(es['vals'])}")
    # stopping checks (smoke) and the clean identity (both stages)
    cj, cb = VJ["conds"].get("clean"), VB["conds"].get("clean")
    chk = {"no_errors": not errs and not skipped and bool(d.get("done", True)), "lens_ok": lens_ok}
    if cj is not None and cb is not None:
        ids = sorted(set(VJ["id"].values()) & set(VB["id"].values()))
        jj, jb = {v: k for k, v in VJ["id"].items()}, {v: k for k, v in VB["id"].items()}
        n_first = sum(1 for i in ids if cj["first"][jj[i]] != cb["first"][jb[i]] or cj["pred"][jj[i]] != cb["pred"][jb[i]])
        ch = [i for i in ids if jj[i] in cj["top"] and jb[i] in cb["top"]]
        n_top = sum(1 for i in ch for q in (0, 1) if cj["top"][jj[i]][q] != cb["top"][jb[i]][q])
        n_txt = sum(1 for i in ids if cj["text"][jj[i]] != cb["text"][jb[i]])
        rows_n = len(ids) + 2 * len(ch)
        chk["clean_vs_base"] = {"items": len(ids), "first_token_differs": n_first, "choice_rows": 2 * len(ch), "leading_letter_differs": n_top, "eight_tokens_differ": n_txt}
        chk["clean_ok"] = rows_n > 0 and (n_first + n_top) <= rows_n / 12
        P(f"  clean condition against the stored call: first token differs on {n_first} of {len(ids)} items, leading letter on {n_top} of {2 * len(ch)} choice rows, "
          f"eight written tokens on {n_txt} of {len(ids)}")
    ra, rb = (TJ.get("HEAVY|L0mean") or {}).get("removed"), (TB.get("HEAVY|L0mean") or {}).get("removed")
    chk["removed_ok"] = bool(ra) and ra > 0 and ra != rb
    P(f"  norm removed by the mean reset: J-lens {rb}, J++ {ra}; by the random control: J-lens {(TB.get('HEAVY|rand_raw') or {}).get('removed')}, "
      f"J++ {(TJ.get('HEAVY|rand_raw') or {}).get('removed')}")
    P(f"  STOPPING CHECKS (smoke): no error or skip {chk['no_errors']}; J++ lens {chk['lens_ok']}; clean equals the stored call {chk.get('clean_ok')}; "
      f"norm removed above zero and not the J-lens value {chk['removed_ok']}")
    OUT["checks"] = chk
    Path(pre + ".txt").write_text("\n".join(L) + "\n")
    Path(pre + ".json").write_text(json.dumps(OUT, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    print("\n".join(L))


if __name__ == "__main__":
    main(sys.argv[1:])
