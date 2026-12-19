"""lw600 Run 54: generic lesions matched on naming loss (Qwen3.6-27B). Pre-registration LW600_prereg_run54.md (binding, committed
2026-12-03 08:04 UTC). Fixed lists: experiments/lw600/data/run54_items_v1.json; reference records for the checks: data/run54_refs_v1.json
(both written by run54_make_data.py before any Run 54 call; hashes in run54_calls.txt).
One container per call: app lw600-r54 (env LW600_APP54), functions run54_smoke (stage "smk") and run54 (stage "run").

Harness. Run 49's, unchanged: experiments/lw600/run49_probe.py is imported (Modal hidden); it imports run44_probe.py with its one hook
line before the arm loop. run49_probe.install(False, alpha) sets Run 49's production bands, streams, arm order and the NOSTOP wrap, so the
container is set up exactly as Run 49's production call (chat means at 24-59 from the same arms, the same items, keep list, hard foils,
text references csub). Run 49's own hook runs first (rendering check, the Run 49 sets r49_conn / word / sent / rep / narr, CONTROL's frozen
alpha); then the Run 54 hook (r54_main) runs everything below with the harness's own closures (run_set, make_edits, text_eval, qrot,
batch_of) and finally empties the arm list, so Run 44's arm loop runs nothing and _run20 saves and returns.
  arms      RAND-NOISE = mode mms (run44_probe._mms_edit_u, k 10, chat means) with alpha = the band's norm-matched alpha x the dose
            (28-59: Run 49's 0.358206; 48-59: calibrated in the smoke call against LATE, results/lw600/run54_alpha.json). Arm name
            "r54|N|<band>|m<dose>[|s<seed>]". Seed s: the stream passed to run_set raised by 10000 * s (seed 0 = the harness's own seed).
            RAND-BASIS = mode dis (R2._basis_edit alpha 1, Q = R2._rotation(D, seed, layer) via the harness's qrot), k_d = the dose.
            Name "r54|B|<band>|k<k>[|s<seed>]". Seed s: the rotation of seed s.
  stage 1   (production) a_name (153 kept items) at every dose of the pre-registered ladder; extension doses; up to five geometric-mean
            steps per target (rounded to 4 decimals for RAND-NOISE, to a whole number for RAND-BASIS); decisions on the 77-item choosing
            half (data file); the damage-matched dose = nearest to the target if within 0.10, else BRACKETED (both bracketing doses, 28-59
            only), else NOT FOUND. Order N28 (targets mean, zero), B28 (mean, zero), N48 (mean). Then naming with seeds 1 and 2 at every
            chosen (or bracketing) dose.
  stage 2   (production) per damage-matched arm: a_recog, r49_word, r49_sent, r49_rep, r49_conn, r49_narr (Run 49's parts A, B, D; a_name is
            stage 1's record, the same computation), Run 50b's matrices by choice (rapm_mc through run50b_probe's ForcedEngine and run_game,
            the suite unchanged), and for 28-59 arms l4, w2, ver, a_prop, fok. Then the seed repeats (seed 1) of the 28-59 mean-target arms:
            r49_word, r49_sent, r49_rep, a_recog, rapm_mc.
  checks    production, before stage 1 (a failure stops the container: mechanical): RAND-NOISE x1 on 28-59 naming = Run 49 CONTROL item by
            item; HEAVY (jin 28-59) naming = Run 49 item by item; HEAVY r49_word / sent / rep replies = Run 49 item by item; INTACT and HEAVY
            matrices = Run 50b item by item (suite's per-item correctness and the choice per item). The smoke call runs all of these plus
            RAND-BASIS k 8 and 16 on 29-59 naming = Run 24 item by item.
  smoke     calibration of 48-59, the checks, timing of naming-only arms (RAND-BASIS 28-59 k 216, RAND-NOISE 48-59 x8) and one full stage-2
            arm (RAND-NOISE 28-59 x8 with every stage-2 set and the matrices).
  guard     a stage-2 arm is started only when the projected time of its sets (cfg proj, from the smoke call) fits before t_hard; a set is
            started only when its own projection fits; stage 1 always finishes unless t_hard itself is passed. Every set is saved as it ends.
Results: /results/lw600/run44/qwen27/<stage>_r54/results.json on paperA-results (Run 44's path rule, tag _r54); r54 block in result["r54"].
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import os
import sys
import time
import traceback
from pathlib import Path

try:
    import modal
except ImportError:
    modal = None

_HERE = Path(__file__).resolve()
WS = _HERE.parents[2] if len(_HERE.parents) >= 3 else _HERE.parent
CODE = "/root/lw600_code"
ITEMS54_REL = "experiments/lw600/data/run54_items_v1.json"
REFS54_REL = "experiments/lw600/data/run54_refs_v1.json"
ITEMS54 = "/root/lw600_items/run54_items_v1.json"
REFS54 = "/root/lw600_items/run54_refs_v1.json"
SEED_STREAM = 10000
ALPHA28 = 0.35820584602675737  # results/lw600/run49_alpha.json
CAL_TOL = 0.10
CAL_START = (0.35, 0.6)
STAGE2_SETS = ["a_recog", "r49_word", "r49_sent", "r49_rep", "rapm_mc", "r49_conn", "r49_narr"]
READER_SETS = ["l4", "w2", "ver", "a_prop", "fok"]
SEED_REPEAT_SETS = ["r49_word", "r49_sent", "r49_rep", "a_recog", "rapm_mc"]
SHORT = ["r49_word", "r49_sent", "r49_rep"]
TARGET_KEYS = {"mean_28_59": "M", "zero_28_59": "Z", "mean_48_59": "M"}


def _code_dir() -> str:
    return CODE if os.path.isdir(CODE) else str(_HERE.parent)


def _import(name: str, fname: str):
    if name in sys.modules:
        return sys.modules[name]
    d = _code_dir()
    if d not in sys.path:
        sys.path.insert(0, d)
    real = sys.modules.get("modal")
    sys.modules["modal"] = None
    try:
        spec = importlib.util.spec_from_file_location(name, os.path.join(d, fname))
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
    finally:
        if real is not None:
            sys.modules["modal"] = real
        else:
            sys.modules.pop("modal", None)
    return mod


R49 = _import("run49_probe_imp54", "run49_probe.py")
P44 = R49.P44
P50B = _import("run50b_probe_imp54", "run50b_probe.py")
P50 = P50B.P50


# ======================================================================================== pure helpers (also used by the CPU test)
def fmt_dose(x) -> str:
    return str(int(x)) if float(x) == int(x) else f"{float(x):g}"


def arm_noise(band: str, m: float, alpha_band: float, seed: int = 0) -> dict:
    a = dict(P44.A20("mms", band, 10, "chat", "B", alpha=float(alpha_band) * float(m)))
    a.update({"name": f"r54|N|{band}|m{fmt_dose(m)}" + (f"|s{seed}" if seed else ""), "text": "none",
              "r54": {"lesion": "RAND-NOISE", "band": band, "dose": float(m), "seed": int(seed), "alpha_band": float(alpha_band)}})
    return a


def arm_basis(band: str, k: int, seed: int = 0) -> dict:
    a = dict(P44.A20("dis", band, None, "chat", "B", kd=int(k), seed=int(seed)))
    a.update({"name": f"r54|B|{band}|k{int(k)}" + (f"|s{seed}" if seed else ""), "text": "none",
              "r54": {"lesion": "RAND-BASIS", "band": band, "dose": int(k), "seed": int(seed)}})
    return a


def anchor(label: str) -> dict:
    if label == "INTACT":
        a = dict(P44.A20("clean", parts="B"))
        a["mu"] = "chat"
    elif label == "HEAVY":
        a = dict(P44.A20("jin", "28-59", 10, "chat", "B"))
    elif label in ("DIS8", "DIS16"):
        a = dict(P44.A20("dis", "29-59", None, "chat", "B", kd=8 if label == "DIS8" else 16, seed=0))
    else:
        raise KeyError(label)
    a.update({"text": "none", "r54": {"lesion": label, "seed": 0}})
    return a


def make_arm(lesion: str, band: str, dose, alpha_band=None, seed: int = 0) -> dict:
    return arm_noise(band, dose, alpha_band, seed) if lesion == "RAND-NOISE" else arm_basis(band, int(dose), seed)


def bracket(vals: dict, t: float):
    """(lo, hi): the first adjacent pair of evaluated doses, in increasing dose, whose naming lies on both sides of the target (naming
    above the target at lo, at or below it at hi); None if there is none"""
    ds = sorted(vals)
    for a, b in zip(ds[:-1], ds[1:]):
        if vals[a] > t >= vals[b] or vals[a] < t <= vals[b]:
            return a, b
    return None


def choose(vals: dict, t: float, tol_accept: float) -> dict:
    """nearest dose to the target (ties: the smaller dose); MATCHED if within tol_accept, else BRACKETED (with the bracketing pair) or
    NOT FOUND"""
    best = min(sorted(vals), key=lambda d: (abs(vals[d] - t), d))
    gap = vals[best] - t
    if abs(gap) <= tol_accept + 1e-12:
        return {"status": "MATCHED", "dose": best, "doses": [best], "naming": vals[best], "minus_target": gap}
    br = bracket(vals, t)
    if br is not None:
        return {"status": "BRACKETED", "dose": None, "doses": list(br), "naming": [vals[br[0]], vals[br[1]]], "nearest": best, "nearest_minus_target": gap}
    return {"status": "NOT FOUND", "dose": None, "doses": [], "nearest": best, "nearest_minus_target": gap}


def search(spec: dict, targets: dict, evalf, tol_step: float, tol_accept: float, max_gm: int, stop=lambda: False) -> dict:
    """the pre-registered dose search for one lesion and band. evalf(dose) -> naming on the choosing half. targets {key: value}, in order.
    Ladder; extension (per target: two higher doses if every ladder dose is above target + tol_step; two lower doses if the lowest ladder
    dose is below target - tol_step); then per target up to max_gm geometric-mean steps between the bracketing doses until some
    evaluated dose is within tol_step of the target; then the choice. stop() ends the search early (time guard; recorded)"""
    vals, order, log_ = {}, [], []

    def ev(d, why):
        d = int(round(d)) if spec["integer"] else float(d)
        if d in vals:
            return d
        if stop():
            raise TimeoutError("time guard")
        vals[d] = float(evalf(d))
        order.append(d)
        log_.append({"dose": d, "why": why, "naming_choose": vals[d]})
        return d

    status = "complete"
    try:
        for d in spec["ladder"]:
            ev(d, "ladder")
        lad = [int(round(d)) if spec["integer"] else float(d) for d in spec["ladder"]]
        ext = []
        for key, t in targets.items():
            if all(vals[d] > t + tol_step for d in lad):
                ext += [("hi", key, d) for d in spec["ext_hi"]]
            if vals[min(lad)] < t - tol_step:
                ext += [("lo", key, d) for d in spec["ext_lo"]]
        for side, key, d in ext:
            ev(d, f"extension {side} ({key})")
        for key, t in targets.items():
            for _ in range(int(max_gm)):
                if any(abs(v - t) <= tol_step + 1e-12 for v in vals.values()):
                    break
                br = bracket(vals, t)
                if br is None:
                    break
                g = math.sqrt(br[0] * br[1])
                g = int(round(g)) if spec["integer"] else round(g, 4)
                if g in vals or (spec["integer"] and g in br):
                    log_.append({"dose": g, "why": f"geometric mean for {key} already evaluated: search stops"})
                    break
                ev(g, f"geometric mean of {fmt_dose(br[0])} and {fmt_dose(br[1])} ({key})")
    except TimeoutError:
        status = "stopped by the time guard"
    res = {"status": status, "naming_choose": {fmt_dose(d): vals[d] for d in sorted(vals)}, "order": [fmt_dose(d) for d in order], "log": log_,
           "choice": {}}
    for key, t in targets.items():
        c = choose(vals, t, tol_accept) if vals else {"status": "NOT FOUND", "doses": []}
        c["target"] = t
        res["choice"][key] = c
    return res


def stage2_plan(stage1: dict) -> list:
    """[(key, lesion, band, target_key, status, dose)] in run order: the main arms (N28M, B28M, N28Z, B28Z, N48M; the lower bracketing
    dose of a BRACKETED arm on 28-59), then the higher bracketing doses. N48 BRACKETED and NOT FOUND get no stage 2"""
    main, second = [], []
    for sk, tk in (("N28", "mean_28_59"), ("B28", "mean_28_59"), ("N28", "zero_28_59"), ("B28", "zero_28_59"), ("N48", "mean_48_59")):
        s = stage1.get(sk)
        if not s:
            continue
        c = s["choice"].get(tk)
        if not c:
            continue
        key = sk + TARGET_KEYS[tk]
        if c["status"] == "MATCHED":
            main.append((key, s["lesion"], s["band"], tk, "MATCHED", c["dose"]))
        elif c["status"] == "BRACKETED" and s["band"] == "28-59":
            main.append((key, s["lesion"], s["band"], tk, "BRACKETED", c["doses"][0]))
            second.append((key, s["lesion"], s["band"], tk, "BRACKETED", c["doses"][1]))
    return main + second


# ======================================================================================== the container side
def r54_main(loc: dict, smoke: bool) -> None:
    import numpy as np
    import torch

    lm, tok, aset, result, cfg = loc["lm"], loc["tok"], loc["aset"], loc["result"], loc["cfg"]
    run_set, make_edits, text_eval, qrot, log, save = loc["run_set"], loc["make_edits"], loc["text_eval"], loc["qrot"], loc["log"], loc["save"]
    R2, R5, C, t_start = loc["R2"], loc["R5"], loc["C"], loc["t_start"]
    t_hard = float(cfg["t_hard"])
    proj = {k: float(v) for k, v in (cfg.get("proj") or {}).items()}
    IT = json.load(open(ITEMS54, encoding="utf-8"))
    REF = json.load(open(REFS54, encoding="utf-8"))
    HALF = set(IT["half_choose_items"])
    REPORT = set(IT["half_report_items"])
    r54 = result.setdefault("r54", {})
    r54.update({"items_sha256": hashlib.sha256(open(ITEMS54, "rb").read()).hexdigest(), "refs_sha256": hashlib.sha256(open(REFS54, "rb").read()).hexdigest(),
                "stage": "smk" if smoke else "run", "checks": {}, "sets_seconds": {}, "skipped": [], "status": "running", "rapm": {}})
    rows_name = result["anomia"]["a_name"]["rows"]

    def now():
        return time.time() - t_start

    def ensure_set(sn):
        if sn not in result["anomia"]:
            raise RuntimeError(f"set {sn} missing")

    # ------------------------------------------------------------------ one set for one arm (Run 44's arm loop body)
    QD = {}

    def Q_of(a):
        if a["mode"] != "dis":
            return None
        key = (a["band"], int(a.get("seed") or 0))
        if key not in QD:
            QD.clear()
            torch.cuda.empty_cache()
            QD[key] = qrot(P44.BANDS[a["band"]], int(a.get("seed") or 0))
        return QD[key]

    def run_one(a, sn):
        ensure_set(sn)
        S = aset[sn]
        seed = int((a.get("r54") or {}).get("seed") or 0)
        stream = P44.STREAMS[sn] + (SEED_STREAM * seed if a["mode"] == "mms" else 0)
        t0 = time.time()
        out, rm = run_set(a, sn, S, stream, Q=Q_of(a), pst=None)
        if sn in P44.GEN_SETS and int(a.get("max_new") or S["max_new"]) > 1:
            for i, o in out.items():
                it = loc["items"][S["rows"][i]["item"]]
                o["first"] = R5.first_word(o["text"])
                o["correct"] = int(R5.name_correct(o["text"], it["accept"]))
        result["anomia"][sn]["conds"][a["name"]] = {str(i): o for i, o in sorted(out.items())}
        result["removed"].setdefault(a["name"], {})[sn] = rm
        sec = time.time() - t0
        result["seconds"].setdefault(a["name"], {})[sn] = sec
        result["arm_specs"][a["name"]] = {k: v for k, v in a.items()}
        r54["sets_seconds"].setdefault(sn, []).append(sec)
        msg = f"  {a['name']} {sn}: {len(out)} prompts, {sec:.0f}s"
        if sn == "a_name":
            msg += f", naming {naming(a['name'])['all']:.3f} (choose {naming(a['name'])['choose']:.3f})"
        log(msg + (f", removed {rm:.4f}" if rm is not None else ""))
        save()
        return out, rm

    def naming(name):
        c = result["anomia"]["a_name"]["conds"][name]
        v = {rows_name[int(j)]["item"]: int(o["correct"]) for j, o in c.items()}
        ch = [x for i, x in v.items() if i in HALF]
        rp = [x for i, x in v.items() if i in REPORT]
        return {"all": float(np.mean(list(v.values()))), "choose": float(np.mean(ch)) if ch else None, "report": float(np.mean(rp)) if rp else None,
                "n": len(v), "n_choose": len(ch), "n_report": len(rp)}

    # ------------------------------------------------------------------ matrices (Run 50b's forced choice, rapm_mc)
    SU = {}
    digit_ids = {d: R2._single_ids(lm, [str(d), " " + str(d)]) for d in range(1, 9)}
    G0 = {"lm": lm, "tok": tok, "eos": loc["eos"], "torch": torch, "C": C, "R2": R2, "EX_MODES": P44.EX_MODES, "make_edits": make_edits,
          "batch_of": loc["batch_of"], "digit_ids": digit_ids}
    FEbase = P50B.make_forced_engine_class(P50)

    class FE54(FEbase):
        def __init__(self, arm, a, G, soff):
            super().__init__(arm, a, G, None)
            self.soff = int(soff)

        def new_game(self, deadline=None, stream=0):
            super().new_game(deadline, int(stream) + self.soff)

    gi = [0]

    def matrices(a):
        if not SU:
            S_ = P50.load_suite(P50.SUITE_REMOTE)
            ref = {"engine": None}
            P50.make_wrapper(S_, ref)
            SU.update(S=S_, ref=ref)
            r54["suite"] = {"commit": P50.SUITE_COMMIT, "stubs": S_["stubs"], "loaded_hashes": S_["loaded_hashes"]}
        Q = Q_of(a)
        G = dict(G0)
        G["make_edits"] = lambda a_, S_, b_, live_, st_, bi_, stats_, ex_: make_edits(a_, S_, b_, live_, st_, bi_, stats_, ex_, Q=Q)
        seed = int((a.get("r54") or {}).get("seed") or 0)
        eng = FE54(a["name"], a, G, SEED_STREAM * seed if a["mode"] == "mms" else 0)
        gi[0] += 1
        t0 = time.time()
        rec = P50B.run_game(SU["S"], SU["ref"], eng, "rapm_mc", 0, f"/tmp/r54_games/{gi[0]:03d}", eval_data=P50.RAPM_REMOTE,
                            deadline=t_start + float(cfg.get("t_kill", t_hard + 60)))
        keep = {k: rec.get(k) for k in ("test", "arm", "s", "seed", "mode", "seconds", "engine_errors", "timeguard", "exception", "cache_misses",
                                         "cache_left", "metrics", "status", "reason")}
        keep["turns"] = [{k: t.get(k) for k in ("i", "n_prompt", "n_new", "stop", "text", "digits", "choice", "greedy_is_option")} for t in rec["turns"]]
        keep["stream"] = eng.stream
        r54["rapm"][a["name"]] = keep
        sec = time.time() - t0
        result["seconds"].setdefault(a["name"], {})["rapm_mc"] = sec
        r54["sets_seconds"].setdefault("rapm_mc", []).append(sec)
        m = rec.get("metrics") or {}
        log(f"  {a['name']} rapm_mc: {rec['status']} {sec:.0f}s, suite {m.get('n_correct')}/30, choice {m.get('choice_correct')}/30"
            + (f" [{rec['reason']}]" if rec.get("reason") else ""))
        save()
        if rec["status"] != "done":
            raise RuntimeError(f"MECHANICAL: matrices {a['name']}: {rec['status']} {rec.get('reason')}")
        return keep

    def run_sets(a, sets):
        """the sets of one arm in order, each with its own time projection"""
        for sn in sets:
            p_ = proj.get(sn, 0.0)
            if now() + p_ > t_hard:
                r54["skipped"].append([a["name"], sn, f"time guard: projected {p_:.0f}s at {now():.0f}s > t_hard {t_hard:.0f}s"])
                log(f"  {a['name']} {sn} skipped (time guard)")
                save()
                continue
            if sn == "rapm_mc":
                matrices(a)
            elif sn == "a_name" and a["name"] in result["anomia"]["a_name"]["conds"]:
                continue
            else:
                run_one(a, sn)

    # ------------------------------------------------------------------ checks
    def chk_naming(name, refkey):
        c = result["anomia"]["a_name"]["conds"][name]
        ref = REF["naming"][refkey]
        keys = sorted(set(c) & set(ref), key=int)
        dc = [k for k in keys if int(c[k]["correct"]) != int(ref[k]["correct"])]
        dt = [k for k in keys if c[k].get("text") != ref[k].get("text")]
        ok = len(keys) == len(ref) == len(c) and not dc
        out = {"pass": ok, "n": len(keys), "n_ref": len(ref), "correct_differs": len(dc), "text_differs": len(dt), "differs_ids": dc[:10],
               "acc": float(np.mean([int(c[k]["correct"]) for k in keys])) if keys else None,
               "acc_ref": float(np.mean([int(ref[k]["correct"]) for k in keys])) if keys else None}
        r54["checks"][f"naming {name} = {refkey}"] = out
        log(f"CHECK naming {name} = {refkey}: {'PASS' if ok else 'FAIL'} {out}")
        return ok

    def chk_short(name):
        ok_all = True
        for sn in SHORT:
            c = result["anomia"][sn]["conds"][name]
            ref = REF["short"][sn]
            keys = sorted(set(c) & set(ref), key=int)
            dt = [k for k in keys if c[k].get("text_raw") != ref[k]]
            ok = len(keys) == len(ref) == len(c) and not dt
            ok_all = ok_all and ok
            r54["checks"][f"short {sn} {name} = HEAVY_r49"] = {"pass": ok, "n": len(keys), "n_ref": len(ref), "text_differs": len(dt), "differs_ids": dt[:10]}
            log(f"CHECK {sn} {name} = Run 49 HEAVY: {'PASS' if ok else 'FAIL'} ({len(dt)} replies differ of {len(keys)})")
        return ok_all

    def chk_matrices(name, label):
        m = (r54["rapm"][name].get("metrics") or {})
        ref = REF["matrices"][label]
        ok = m.get("per_item") == ref["per_item"] and m.get("choice_per_turn") == ref["choice_per_turn"]
        r54["checks"][f"matrices {name} = Run 50b {label}"] = {"pass": bool(ok), "suite": m.get("n_correct"), "suite_ref": ref["n_correct"],
                                                               "choice": m.get("choice_correct"), "choice_ref": ref["choice_correct"],
                                                               "per_item_differs": [i for i, (x, y) in enumerate(zip(m.get("per_item") or [], ref["per_item"])) if x != y],
                                                               "choice_differs": [i for i, (x, y) in enumerate(zip(m.get("choice_per_turn") or [], ref["choice_per_turn"])) if x != y]}
        log(f"CHECK matrices {name} = Run 50b {label}: {'PASS' if ok else 'FAIL'} (suite {m.get('n_correct')} vs {ref['n_correct']}, choice "
            f"{m.get('choice_correct')} vs {ref['choice_correct']})")
        return bool(ok)

    def mech(why):
        r54["mechanical_stop"] = why
        r54["status"] = "mechanical stop: " + why
        log("MECHANICAL FAILURE: " + why + " -- stopping")
        save()

    intact, heavy = anchor("INTACT"), anchor("HEAVY")
    n1 = arm_noise("28-59", 1, ALPHA28)

    def run_checks():
        run_one(n1, "a_name")
        if not chk_naming(n1["name"], "CONTROL_r49"):
            return "RAND-NOISE x1 on 28-59 naming differs from Run 49's CONTROL"
        run_one(heavy, "a_name")
        if not chk_naming(heavy["name"], "HEAVY_r49"):
            return "HEAVY naming differs from Run 49's"
        for sn in SHORT:
            run_one(heavy, sn)
        if not chk_short(heavy["name"]):
            return "HEAVY's short subtests differ from Run 49's"
        matrices(intact)
        if not chk_matrices(intact["name"], "INTACT"):
            return "INTACT matrices differ from Run 50b's"
        matrices(heavy)
        if not chk_matrices(heavy["name"], "HEAVY"):
            return "HEAVY matrices differ from Run 50b's"
        return None

    # ================================================================== smoke
    if smoke:
        t0 = time.time()
        late = dict(P44.A20("jin", "48-59", 10, "chat", "B"))
        cal = {"trials": [], "tol": CAL_TOL, "band": "48-59", "texts": "csub (Run 20's 100 chat-wrapped neutral texts, every third of 300)",
               "rule": "run49_probe's calibration (lesion_formats.calibrate's logic) with LATE (jin 48-59 k10 chat) in place of HEAVY"}
        rl = text_eval(late, "csub")
        rJ = float(rl["removed"])
        cal["late"] = {"removed": rJ, "flip": rl["flip"], "kl": rl["kl"]}
        log(f"r54 calibration 48-59: LATE realised removed {rJ:.5f} (flip {rl['flip']:.4f}, kl {rl['kl']:.4f})")

        def realized(alpha):
            r_ = text_eval(dict(P44.A20("mms", "48-59", 10, "chat", "B", alpha=float(alpha))), "csub")
            cal["trials"].append({"alpha": float(alpha), "removed": float(r_["removed"]), "flip": r_["flip"], "kl": r_["kl"]})
            log(f"  mms 48-59 alpha {alpha:.4f}: removed {r_['removed']:.5f} (ratio to LATE {r_['removed'] / rJ:.4f}), flip {r_['flip']:.4f}")
            return float(r_["removed"])

        trials = [(a_, realized(a_)) for a_ in CAL_START]
        for _ in range(4):
            (a1, x1), (a2, x2) = sorted(trials, key=lambda t: abs(np.log(t[1] / rJ)))[:2]
            slope = (np.log(x2) - np.log(x1)) / (np.log(a2) - np.log(a1)) if a1 != a2 and x1 != x2 else 1.0
            alpha = float(np.clip(np.exp(np.log(a1) + (np.log(rJ) - np.log(x1)) / max(slope, 0.2)), 0.02, 3.0))
            xn = realized(alpha)
            trials.append((alpha, xn))
            if abs(xn / rJ - 1) <= CAL_TOL:
                break
        best = min(trials, key=lambda t: abs(np.log(t[1] / rJ)))
        cal.update({"alpha": float(best[0]), "ratio_late": rJ, "ratio_noise": float(best[1]), "rel": float(best[1] / rJ),
                    "within_tol": bool(abs(best[1] / rJ - 1) <= CAL_TOL), "seconds": time.time() - t0})
        r54["calibration_48_59"] = cal
        alpha48 = float(best[0])
        log(f"r54 alpha 48-59 {alpha48:.5f}: noise removed {best[1]:.5f} vs LATE {rJ:.5f} (rel {best[1] / rJ:.4f}, within tol {cal['within_tol']})")
        save()
        why = run_checks()
        if why:
            mech(why)
            return
        for lb, rk in (("DIS8", "dis8_r24"), ("DIS16", "dis16_r24")):
            a = anchor(lb)
            run_one(a, "a_name")
            if not chk_naming(a["name"], rk):
                mech(f"RAND-BASIS {lb} on 29-59 naming differs from Run 24's")
                return
        QD.clear()
        torch.cuda.empty_cache()
        # timing: naming-only arms of the other two streams, then one full stage-2 arm (RAND-NOISE 28-59 x8)
        run_one(arm_basis("28-59", 216), "a_name")
        run_one(arm_noise("48-59", 8, alpha48), "a_name")
        QD.clear()
        torch.cuda.empty_cache()
        full = arm_noise("28-59", 8, ALPHA28)
        run_one(full, "a_name")
        run_sets(full, STAGE2_SETS + READER_SETS)
        r54["timing_full_arm"] = {"arm": full["name"], "seconds": result["seconds"].get(full["name"], {})}
        r54["status"] = "smoke complete" if not r54["skipped"] else "smoke partial (time guard)"
        save()
        return

    # ================================================================== production
    alpha48 = float(cfg["r54_alpha48"])
    ALPHA = {"28-59": ALPHA28, "48-59": alpha48}
    r54["alpha"] = ALPHA
    why = run_checks()
    if why:
        mech(why)
        return
    # ---- stage 1
    TV = {k: float(v["value"]) for k, v in IT["targets"].items()}
    st1 = {}
    r54["stage1"] = st1
    guard1 = lambda: now() > t_hard  # noqa: E731  stage 1 finishes unless t_hard itself is passed
    for sk in ("N28", "B28", "N48"):
        sp = IT["searches"][sk]
        lesion, band = sp["lesion"], sp["band"]
        names = {}

        def evalf(d, lesion=lesion, band=band, names=names):
            a = make_arm(lesion, band, d, ALPHA.get(band))
            if a["name"] not in result["anomia"]["a_name"]["conds"]:
                run_one(a, "a_name")
            names[fmt_dose(d)] = a["name"]
            return naming(a["name"])["choose"]

        t0 = time.time()
        res = search(sp, {k: TV[k] for k in sp["targets"]}, evalf, float(IT["tol_step"]), float(IT["tol_accept"]), int(IT["max_gm_steps_per_target"]),
                     stop=guard1)
        res.update({"lesion": lesion, "band": band, "arm_names": names, "seconds": time.time() - t0,
                    "per_dose": {d: {**naming(nm), "removed": (result["removed"].get(nm) or {}).get("a_name"),
                                     "alpha": (ALPHA[band] * float(d)) if lesion == "RAND-NOISE" else None} for d, nm in names.items()}})
        for key, c in res["choice"].items():
            for d in c.get("doses", []):
                c.setdefault("arm_names", []).append(names[fmt_dose(d)])
                c.setdefault("report_half", []).append(naming(names[fmt_dose(d)])["report"])
            log(f"STAGE 1 {sk} {key}: {c['status']} doses {c.get('doses')} naming {c.get('naming')} (target {c['target']:.3f})")
        st1[sk] = res
        QD.clear()
        torch.cuda.empty_cache()
        save()
        if res["status"] != "complete":
            r54["status"] = "partial: stage 1 stopped by the time guard"
            save()
            return
    plan = stage2_plan(st1)
    r54["stage2_plan"] = [{"key": k, "lesion": l, "band": b, "target": t, "status": s, "dose": d, "arm": make_arm(l, b, d, ALPHA.get(b))["name"]}
                          for k, l, b, t, s, d in plan]
    r54["stage1_known_at_s"] = now()
    save()
    # ---- stage 1: naming with two further seeds at every chosen dose
    seen = []
    for k, l, b, t, s, d in plan:
        if (l, b, d) in seen:
            continue
        seen.append((l, b, d))
        for sd in (1, 2):
            if now() + proj.get("a_name", 0.0) > t_hard:
                r54["skipped"].append([make_arm(l, b, d, ALPHA.get(b), sd)["name"], "a_name", "time guard"])
                continue
            run_one(make_arm(l, b, d, ALPHA.get(b), sd), "a_name")
        QD.clear()
    # ---- stage 2
    done_arms = []
    for k, l, b, t, s, d in plan:
        a = make_arm(l, b, d, ALPHA.get(b))
        if a["name"] in done_arms:
            continue
        sets = STAGE2_SETS + (READER_SETS if b == "28-59" else [])
        need = sum(proj.get(sn, 0.0) for sn in sets)
        if now() + need > t_hard:
            r54["skipped"].append([a["name"], "arm", f"time guard: projected {need:.0f}s at {now():.0f}s > t_hard {t_hard:.0f}s"])
            log(f"stage 2 {k} {a['name']}: not started (time guard)")
            save()
            continue
        log(f"stage 2 {k} ({s}, target {t}): {a['name']}")
        run_sets(a, sets)
        done_arms.append(a["name"])
        QD.clear()
        torch.cuda.empty_cache()
    # ---- seed repeats of the 28-59 mean-target arms
    for k, l, b, t, s, d in plan:
        if not (b == "28-59" and t == "mean_28_59"):
            continue
        a = make_arm(l, b, d, ALPHA.get(b), 1)
        need = sum(proj.get(sn, 0.0) for sn in SEED_REPEAT_SETS)
        if now() + need > t_hard:
            r54["skipped"].append([a["name"], "arm", "time guard"])
            continue
        log(f"seed repeat {k}: {a['name']}")
        run_sets(a, SEED_REPEAT_SETS)
        QD.clear()
    r54["status"] = "complete" if not r54["skipped"] else "partial (time guard skips listed)"
    save()


def _run54(model_key: str, stage: str, cfg: dict, hf_vol, res_vol) -> dict:
    if stage not in ("smk", "run"):
        raise RuntimeError("stage must be 'smk' or 'run' ('smoke' would shrink Run 44's means and items)")
    smk = stage == "smk"
    cfg = dict(cfg)
    cfg["parts"] = "B"
    cfg.setdefault("text_parts", ["csub"])
    cfg["r49_alpha"] = ALPHA28
    cfg.pop("r49_ids", None)
    cfg.pop("r49_calibrate", None)
    R49.install(False, ALPHA28)  # Run 49's production setup in both stages (bands, streams, arm order -> chat means at 24-59)
    h49 = R49.make_hook(cfg)

    def hook(loc):
        h49(loc)
        try:
            r54_main(loc, smk)
        except Exception as e:  # noqa: BLE001  any error ends the work: recorded, saved, nothing further is run
            r54 = loc["result"].setdefault("r54", {})
            r54["error"] = {"error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()[-4000:]}
            r54["status"] = "error: " + f"{type(e).__name__}: {str(e)[:300]}"
            loc["log"](f"r54 ERROR {type(e).__name__}: {str(e)[:300]}")
            loc["save"]()
        loc["arms"].clear()

    P44._R49_HOOK = hook
    r = P44._run20(model_key, stage, cfg, hf_vol, res_vol)
    r["lw600_run"] = "run54"
    r["r49_zipf"] = R49._zipf_all(r)
    return r


MODAL_TIMEOUT_S = int(os.environ.get("LW600_T54P", "4500"))
SMOKE_TIMEOUT_S = int(os.environ.get("LW600_T54S", "900"))
STARTUP_TIMEOUT_S = 90
if modal is not None:
    V1 = WS / "references" / "jspace-preference-v1"
    app = modal.App(os.environ.get("LW600_APP54", "lw600-r54"))
    hf_vol = modal.Volume.from_name("jspace-hf-cache", create_if_missing=True)
    res_vol = modal.Volume.from_name("paperA-results", create_if_missing=True)
    image = (
        modal.Image.debian_slim(python_version="3.11")
        .apt_install("git")
        .pip_install("torch==2.15.0", "transformers==5.23.0", "huggingface_hub", "accelerate", "safetensors", "numpy", "scipy", "scikit-learn", "pyyaml")
        .pip_install("git+https://github.com/anthropics/jacobian-lens.git")
        .pip_install("wordfreq==3.1.1")
        .env({"HF_HOME": "/cache/hf", "TOKENIZERS_PARALLELISM": "false", "PYTHONPATH": "/root/src"})
        .add_local_dir(str(V1 / "src" / "jsp"), "/root/src/jsp")
        .add_local_file(str(WS / P44.POOL_REL), P44.PATHS["pool"])
    )
    for f_ in ("lesion_formats.py", "lesion_answers.py", "run16_mhanomia.py", "run19_ll_operator.py", "run20_chatmu.py", "lesion_anomia.py", "run9c_lesion.py",
               "run9d_lesion.py", "run44_probe.py", "run49_probe.py", "run50_probe.py", "run50b_probe.py"):
        image = image.add_local_file(str(_HERE.parent / f_), f"{CODE}/{f_}")
    for f_ in ("anomia_items_v1.json", "run9a_fictional_v1.json", "run16_items_v1.json", "run20c_th_keep.json", "run49_items_v1.json", "run54_items_v1.json",
               "run54_refs_v1.json"):
        image = image.add_local_file(str(WS / "experiments" / "lw600" / "data" / f_), f"/root/lw600_items/{f_}")
    image = image.add_local_file(str(WS / P50.RAPM_REL), P50.RAPM_REMOTE).add_local_dir(str(WS / P50.SUITE_REL), P50.SUITE_REMOTE)
    SECRETS = [modal.Secret.from_name("huggingface-secret")]
    _KW = dict(image=image, gpu="H100", volumes={"/cache": hf_vol, "/results": res_vol}, secrets=SECRETS, startup_timeout=STARTUP_TIMEOUT_S,
               memory=98304, cpu=8, scaledown_window=2)

    @app.function(timeout=SMOKE_TIMEOUT_S, **_KW)
    def run54_smoke(model_key: str, stage: str, cfg_json: str = "{}") -> dict:
        """Run 54 smoke: calibration of 48-59, the checks, timing"""
        out = _run54(model_key, stage, json.loads(cfg_json or "{}"), hf_vol, res_vol)
        out["modal_timeout_s"] = SMOKE_TIMEOUT_S
        return out

    @app.function(timeout=MODAL_TIMEOUT_S, **_KW)
    def run54(model_key: str, stage: str, cfg_json: str = "{}") -> dict:
        """Run 54 production: checks, stage 1 (dose search), stage 2 (battery), seed repeats"""
        out = _run54(model_key, stage, json.loads(cfg_json or "{}"), hf_vol, res_vol)
        out["modal_timeout_s"] = MODAL_TIMEOUT_S
        return out
