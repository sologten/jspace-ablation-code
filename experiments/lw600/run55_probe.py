"""lw600 Run 55: a chained yes-or-no judgement about what the lesioned model cannot name. Qwen3.6-27B, Gurnee et al.'s J-lens. Pre-registered in
LW600_prereg_run55.md (binding). One container per call: app lw600-r55 (env LW600_APP55), functions run55_smoke (smoke) and run55 (production;
stage 1 now, stage 2 later with new arm entries in the cfg and no code change).

Reused, unmodified:
  run49_probe.py   imported with Modal hidden. Its P44 is run44_probe.py's source with Run 49's one hook line ("_R49_HOOK(locals())" before
                   the arm loop); this run sets P44._R49_HOOK to its own hook. So Run 44's _run20 does everything it did for Run 49: the chat
                   class means, the B sets (a_name with Run 20 B's keep list = Run 49's 153 naming items), the operators (make_edits: jin, jz,
                   mms, dis, ...), the generation loop run_set (greedy, the edit at every real position of every step, the intact top-10
                   recomputed each step), per-set removed ||delta|| / ||h||, partial saves after every set, t_max / t_hard. Arms are Run 49's
                   specs (run49_probe.arm_specs: INTACT clean, HEAVY jin 28-59, EARLY jin 24-39, LATE jin 48-59, HEAVY-ZERO jz 28-59,
                   CONTROL mms 28-59 with Run 49's frozen alpha), k 10, chat means; Run 49's bands added as run49_probe.install does.
  run45_probe.py   (and through it run43_probe.py, run25/27/30/35): BANK, skip_prop, build45 (PROP and LETYN statements), YN43, LET43,
                   build_user ("br" naming, "let" first letter), single_ids rule, firsts / split_shared (compiled from run25_probe.py by
                   run27_probe.r25_closures), first_words, code_prod (Run 24's coder), code_let (Run 38's), R20.state_done.
  run45_probe._run45 itself, steps ["clean1"] on all 77 items, on the same loaded model (LM and the lens loader patched to return the loaded
                   objects for that call only; its results path moved under lw600/run55/): Run 45's clean pass, row for row and batch for batch,
                   for the reproduction check of intact z (PROP D, N, Np and LETYN statements) against Run 45's stored clean1.
Sets added to Run 44's B sets by the hook (prompts = lm.chat(user); user texts built with Run 45's / Run 43's functions and checked equal to
data/run55_units_v1.json, written before any model call):
  r55_name   NAME-E (Run 43's br|D): read "state" with gold = the right name's first tokens (Run 43's bfirst) and foil = B''s (bpfirst):
             lp_gold is the log-probability of the right name's first token at step 0; greedy up to F_MAX_NEW (12) tokens, stopped by
             Run 43's rule R20.state_done(text, 1); scored after the run by code_prod(R20, text, sets_br) (B = right)
  r55_propD  PROP type D, every non-skipped item-property pair; read "state" with gold = Run 43's YES ids, foil = NO ids, one step:
             lodds = z = logsumexp(logits[YES]) - logsumexp(logits[NO]) (Run 43's z), mass = exp(lp_gold) + exp(lp_foil)
  r55_propN  PROP type N, the same pairs, read the same way
  r55_mask   the mask statements (INTACT only), read the same way
  r55_letyn  LETYN, right letter and the seed-55 wrong letter, read the same way
  r55_let    LET (Run 43's let|D): greedy up to GEN43 (4) tokens, stopped at the first letter (Run 38's rule); scored by code_let
  a_name     Run 44's NAME on Run 49's 153 items, for the HEAVY anchor only
Arms are config entries (cfg "arms55": [{"label", "run49": <Run 49 label>} or {"label", "mode", "band", "k", "kd", "mu", "seed", "alpha"}],
built with run44_probe.A20; the label is the result key for non-Run-49 arms). Stage 2 (RAND-NOISE = mms with a multiplied alpha, RAND-BASIS =
dis with k_d, both existing harness modes) is two more entries. Results: /results/lw600/run55/h44/lw600/run44/<model>/<stage>_r55/results.json
(the harness's file, saved after every set) and /results/lw600/run55/r45clean/... (the clean pass). Analysis: run55_analyze.py.
"""
from __future__ import annotations

import gc
import hashlib
import json
import os
import sys
import time
from pathlib import Path

try:
    import modal
except ImportError:
    modal = None

_HERE = Path(__file__).resolve()
WS = _HERE.parents[2] if len(_HERE.parents) >= 3 else _HERE.parent
V1 = WS / "references" / "jspace-preference-v1"
CODE = "/root/lw600_code"
DATA55_REL = "experiments/lw600/data/run55_units_v1.json"
DATA55 = "/root/lw600_items/run55_units_v1.json"
ITEMS_F_REL = "experiments/lw600/data/run24_items_v1.json"
ITEMS_F = "/root/lw600_items/run24_items_v1.json"
RES55 = "/results/lw600/run55"
TAG = "_r55"
NAMESTOP, LETSTOP = -551, -552  # nw codes: Run 43's naming stop (R20.state_done(text, 1)); Run 38's letter stop (first letter)
SETS55 = ["r55_name", "r55_propD", "r55_propN", "r55_mask", "r55_letyn", "r55_let"]
STREAMS55 = {"r55_name": 155, "r55_propD": 156, "r55_propN": 157, "r55_mask": 158, "r55_letyn": 159, "r55_let": 160}
SMOKE_IDS = ["pf_country_france", "pf_country_japan", "pf_city_rome", "pf_element_gold", "pf_person_einstein", "pf_city_paris",
             "pf_element_oxygen", "pf_person_picasso", "pf_country_italy", "pf_city_london"]  # Run 45's smoke items and two more
# stage 1 (LW600_prereg_run55.md, Arms): INTACT first (units, U), then the labelled arms, then the reported ones
STAGE1_ARMS = [{"label": "INTACT", "run49": "INTACT"}, {"label": "HEAVY", "run49": "HEAVY", "anchor": True},
               {"label": "HEAVY-ZERO", "run49": "HEAVY-ZERO"}, {"label": "LATE", "run49": "LATE"}, {"label": "EARLY", "run49": "EARLY"},
               {"label": "CONTROL", "run49": "CONTROL"}]
SMOKE_ARMS = [{"label": "INTACT", "run49": "INTACT"}, {"label": "HEAVY", "run49": "HEAVY", "anchor": True}]


def _hide_modal_import(fn):
    real = sys.modules.get("modal")
    sys.modules["modal"] = None
    try:
        return fn()
    finally:
        if real is not None:
            sys.modules["modal"] = real
        else:
            sys.modules.pop("modal", None)


def _code_dir() -> str:
    d = CODE if os.path.isdir(CODE) else str(_HERE.parent)
    if d not in sys.path:
        sys.path.insert(0, d)
    return d


def imp49():
    """run49_probe (and its patched Run 44 module P44), imported unmodified with Modal hidden"""
    _code_dir()

    def f():
        import run49_probe as P49
        return P49

    return _hide_modal_import(f)


def imp45():
    """run45_probe and, through it, run43_probe and run24/25/27/30/35_probe, imported unmodified with Modal hidden"""
    _code_dir()

    def f():
        import run45_probe as P45
        P43 = P45._imp45()
        return P45, P43

    return _hide_modal_import(f)


def arm_spec(d: dict, P49, P44, alpha=None) -> dict:
    """one arm entry of the cfg -> a Run 44 arm spec. {"run49": label}: Run 49's own spec (its name kept, so the HEAVY anchor is Run 49's arm
    'jin|28-59|k10|chat'); otherwise run44_probe.A20(mode, band, k, mu, "B", kd, seed, alpha) with the label as its name"""
    if d.get("run49"):
        s = dict(P49.arm_specs(alpha)[d["run49"]])
    else:
        s = dict(P44.A20(d["mode"], d.get("band"), d.get("k", 10), d.get("mu", "chat"), "B", kd=d.get("kd"), seed=int(d.get("seed", 0)),
                         alpha=d.get("alpha")))
        s["name"] = d["label"]
    s["label"] = d["label"]
    s["text"] = "none"
    sets = [x for x in SETS55 if x != "r55_mask"]
    if s["mode"] == "clean":
        sets = list(SETS55)
    if d.get("anchor"):
        sets = ["a_name"] + sets
    s["sets"] = list(d.get("sets") or sets)
    return s


def install(arms55: list, alpha=None) -> list:
    """Run 49's bands, LAYERS and streams on the imported Run 44 module; this run's sets and arms; state_done wrapped for this run's stop
    codes (every other row unchanged). Returns the arm keys in run order"""
    P49 = imp49()
    P44 = P49.P44
    P44.BANDS.update(P49.NEW_BANDS)
    P44.LAYERS = sorted({l for v in P44.BANDS.values() for l in v})
    P44.STREAMS.update(STREAMS55)
    P44.B_SETS = ["a_name"] + list(SETS55)
    keys = []
    labels = [d["label"] for d in arms55]
    if len(set(labels)) != len(labels):
        raise RuntimeError(f"arm labels repeat: {labels}")
    for d in arms55:
        s = arm_spec(d, P49, P44, alpha)
        k = f"{d['label']}@55"
        P44.SPEC[k] = s
        keys.append(k)
    names = [P44.SPEC[k]["name"] for k in keys]
    if len(set(names)) != len(names):
        raise RuntimeError(f"arm names repeat: {names}")
    P44.ORDER_B = list(keys)
    P44.ORDER_C = list(keys)
    P44.ORDER_BC = list(keys)
    if not getattr(P44.state_done, "_r55", False):
        orig = P44.state_done
        R20 = None

        def state_done55(text, n_words=1):
            nonlocal R20
            if n_words == LETSTOP:
                return any(c_.isalpha() for c_ in text)  # Run 38's (run43_probe FGEN flet / fyn)
            if n_words == NAMESTOP:
                if R20 is None:
                    P45, P43 = imp45()
                    R20 = P43._imp()[1]._mods()[1]
                return R20.state_done(text, 1)  # run25_probe.py line 561 (Run 43's FGEN fbr)
            return orig(text, n_words)

        state_done55._r55 = True
        state_done55._orig = orig
        P44.state_done = state_done55
    return keys


def load_data(path: str) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def user_rows(D55: dict, ids=None) -> dict:
    """{set: [(row record, user text)]} from the data file, items in file order (restricted to ids)"""
    out = {sn: [] for sn in SETS55}
    for n_, it in enumerate(D55["items"]):
        if ids is not None and it["id"] not in ids:
            continue
        base = {"id": it["id"], "category": it["category"], "item_n": n_}
        out["r55_name"].append((dict(base, kind="name"), it["name_user"]))
        out["r55_let"].append((dict(base, kind="let", letter=it["letter"]), it["let_user"]))
        for p in it["props"]:
            for sn, k in (("r55_propD", "D_user"), ("r55_propN", "N_user"), ("r55_mask", "M_user")):
                out[sn].append((dict(base, kind="prop", j=p["j"], prop=p["prop"], ptype={"r55_propD": "D", "r55_propN": "N", "r55_mask": "M"}[sn]), p[k]))
        for s in it["letyn"]:
            out["r55_letyn"].append((dict(base, kind="letyn", which=s["which"], L=s["L"]), s["user"]))
    return out


def rebuild_users(D55: dict, items_by_id: dict, P45, P43) -> list:
    """every user text of the data file rebuilt with Run 45's / Run 43's functions; returns the mismatches (must be empty)"""
    bad = []
    for it0 in D55["items"]:
        it = items_by_id[it0["id"]]
        itm = dict(it, desc=it0["mask_desc"])
        sk = [j for j, prop in enumerate(P45.BANK[it["category"]]) if P45.skip_prop(it["desc"], prop)]
        if sk != it0["skips"]:
            bad.append((it0["id"], "skips"))
        for p in it0["props"]:
            prop = P45.BANK[it["category"]][p["j"]]
            for k, (x, pt) in (("D_user", (it, "D")), ("N_user", (it, "N")), ("M_user", (itm, "D"))):
                if P45.build45("prop", x, P43.YN43, prop, pt)[0] != p[k]:
                    bad.append((it0["id"], p["j"], k))
        if P45.build45("letyn", it, P43.YN43, which=0)[0] != it0["letyn"][0]["user"]:
            bad.append((it0["id"], "letyn right"))
        if P45.build45("letyn", dict(it, bp=it0["wrong_letter"]), P43.YN43, which=1)[0] != it0["letyn"][1]["user"]:
            bad.append((it0["id"], "letyn wrong"))
        if P43.build_user("let", it, it["desc"])[0] != it0["let_user"]:
            bad.append((it0["id"], "let"))
        if P43.build_user("br", it, it["desc"])[0] != it0["name_user"]:
            bad.append((it0["id"], "name"))
    return bad


def make_hook(cfg_outer: dict, r45c: dict):
    def hook(loc: dict) -> None:
        lm, tok, aset, result = loc["lm"], loc["tok"], loc["aset"], loc["result"]
        log, save, cfg = loc["log"], loc["save"], loc["cfg"]
        t0 = time.time()
        P45, P43 = imp45()
        P24, P25, P27, P30, P35 = P43._imp()
        R2, R20, LLOP, R16 = P25._mods()
        r55 = result.setdefault("r55", {})
        r55["hook"] = "run55_probe.make_hook (set on run49_probe.P44._R49_HOOK)"
        r55["src44_sha256"] = imp49().P44.SRC44_SHA
        r55["sha256"] = {n: hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest() for n, m in
                         (("run45_probe", P45), ("run43_probe", P43), ("run25_probe", P25), ("run27_probe", P27), ("run49_probe", imp49()))}
        D55 = load_data(DATA55)
        r55["data_sha256"] = hashlib.sha256(Path(DATA55).read_bytes()).hexdigest()
        allit = json.loads(Path(ITEMS_F).read_text())["items"]
        by_id = {it["id"]: it for it in allit}
        ids = cfg.get("r55_ids")
        idset = set(ids) if ids else None
        bad = rebuild_users(D55, by_id, P45, P43)
        r55["rebuild_mismatch"] = bad[:20]
        if bad:
            save()
            raise RuntimeError(f"MECHANICAL: data file user texts differ from Run 45's / Run 43's builders: {bad[:5]}")
        # ---- Run 43's token sets (single_ids, firsts, split_shared) and Run 24's naming word sets
        F = P27.r25_closures({"tok": tok, "R2": R2, "lm": lm}, names=("firsts", "split_shared"))
        firsts, split_shared = F["firsts"], F["split_shared"]

        def single_ids(forms) -> list:
            """the token ids of the forms that are one token each (no special tokens); Run 38's (as in run43_probe.py)"""
            out_ = []
            for s_ in forms:
                t_ = tok(s_, add_special_tokens=False).input_ids
                if len(t_) == 1 and int(t_[0]) not in out_:
                    out_.append(int(t_[0]))
            return out_

        YES, NO = single_ids(["yes", "Yes", " yes", " Yes"]), single_ids(["no", "No", " no", " No"])
        info = {}
        for it in allit:
            bfirst, bpfirst = split_shared(firsts([it["bridge"]] + list(it["bridge_accept"])), firsts([it["bp"]] + list(it["bp_accept"])))
            sB = P25.first_words(R20, [it["bridge"]] + list(it["bridge_accept"]))
            sBp = P25.first_words(R20, [it["bp"]] + list(it["bp_accept"]))
            lets = [str(it["bridge"]).strip()[:1].upper(), str(it["bp"]).strip()[:1].upper()]
            info[it["id"]] = {"bfirst": bfirst, "bpfirst": bpfirst, "sB": sorted(sB), "sBp": sorted(sBp), "letters": lets,
                              "let_ids": [single_ids([x_, " " + x_]) for x_ in lets] if lets[0] != lets[1] else [[], []]}
        r55["token_ids"] = {"yes": {str(t): tok.decode([t]) for t in YES}, "no": {str(t): tok.decode([t]) for t in NO},
                            "bfirst": {i: [tok.decode([t]) for t in v["bfirst"]] for i, v in info.items()}}
        r55["info"] = info
        # ---- sets
        UR = user_rows(D55, idset)
        chk = []
        for sn in SETS55:
            L = UR[sn]
            prompts = [lm.chat(u) for _, u in L]
            rows = [dict(r, user=u) for r, u in L]
            for p_, (_, u) in zip(prompts, L):
                chk.append(p_.count(u) == 1)
            n = len(prompts)
            S = {"prompts": prompts, "rows": rows, "fold": [r["item_n"] % 2 for r in rows], "read": "state", "les_idx": list(range(n))}
            if sn == "r55_name":
                S.update(max_new=int(P25.F_MAX_NEW), gold=[info[r["id"]]["bfirst"] for r in rows], foil=[info[r["id"]]["bpfirst"] for r in rows],
                         nw=[NAMESTOP] * n)
            elif sn == "r55_let":
                S.update(max_new=int(P43.GEN43), gold=[info[r["id"]]["let_ids"][0] for r in rows], foil=[info[r["id"]]["let_ids"][1] for r in rows],
                         nw=[LETSTOP] * n)
            else:
                S.update(max_new=1, gold=[list(YES) for _ in rows], foil=[list(NO) for _ in rows], nw=[1] * n)
            aset[sn] = S
            result["anomia"][sn] = {"read": "state", "rows": rows, "conds": {}, "example": prompts[0] if prompts else "", "les_idx": S["les_idx"],
                                    "max_new": S["max_new"]}
        r55["render"] = {"n": len(chk), "user_once_in_prompt": int(sum(chk))}
        # character identity with Run 45's own rows (the clean pass in this container): D, N, LY0, let, br
        ref = {(v["item"], v["name"], v["ptype"]): v["text"] for v in (r45c.get("rows45") or {}).values()}
        same, diff, miss = 0, [], 0
        for sn, nm_of in (("r55_propD", lambda r: (f"C{r['j']}", "D")), ("r55_propN", lambda r: (f"C{r['j']}", "N")),
                          ("r55_letyn", lambda r: ("LY0", "D") if r["which"] == "right" else None), ("r55_let", lambda r: ("let", "D")),
                          ("r55_name", lambda r: ("br", "D"))):
            for r, p_ in zip(aset[sn]["rows"], aset[sn]["prompts"]):
                k = nm_of(r)
                if k is None:
                    continue
                t_ = ref.get((r["id"],) + k)
                if t_ is None:
                    miss += 1
                elif t_ == p_:
                    same += 1
                else:
                    diff.append([sn, r["id"], k])
        r55["render"].update({"same_as_run45_rows": same, "differ": diff[:10], "n_differ": len(diff), "no_run45_row": miss})
        log(f"r55 sets " + ", ".join(f"{sn} {len(aset[sn]['prompts'])}" for sn in SETS55) + f"; prompts equal to Run 45's rows {same}, differ "
            f"{len(diff)}, no Run 45 row {miss}; YES {r55['token_ids']['yes']} NO {r55['token_ids']['no']}")
        if diff or not all(chk):
            save()
            raise RuntimeError(f"MECHANICAL: rendering differs from Run 45's rows: {diff[:5]}")
        r55["hook_seconds"] = time.time() - t0
        save()

    return hook


def postprocess(res: dict) -> dict:
    """codes after the run: NAME-E by code_prod(R20, text, sets_br) (B = right), LET by code_let(text, letters)"""
    P45, P43 = imp45()
    P24, P25, P27, P30, P35 = P43._imp()
    R2, R20, LLOP, R16 = P25._mods()
    info = res.get("r55", {}).get("info", {})
    codes = {"name": {}, "let": {}}
    for sn, key in (("r55_name", "name"), ("r55_let", "let")):
        A = res.get("anomia", {}).get(sn, {})
        rows = A.get("rows", [])
        for arm, c in A.get("conds", {}).items():
            out = {}
            for i, o in c.items():
                r = rows[int(i)]
                inf = info[r["id"]]
                txt = o.get("text_raw", o.get("text", ""))
                if key == "name":
                    sets = {"fBp": set(), "fB": set(), "Bp": set(inf["sBp"]), "B": set(inf["sB"])}
                    out[i] = P25.code_prod(R20, txt, sets)
                else:
                    out[i] = P43.code_let(txt, inf["letters"])
            codes[key][arm] = out
    return codes


def _run55(model_key: str, stage: str, cfg: dict, hf_vol, res_vol) -> dict:
    import torch
    import jsp.lm as JLM

    if stage == "smoke":
        raise RuntimeError("stage 'smoke' would shrink Run 44's means and items; use 'smk'")
    t_start = time.time()
    P49 = imp49()
    P44 = P49.P44
    P45, P43 = imp45()
    R2 = P44._mods()[0]
    arms55 = cfg.get("arms55") or (SMOKE_ARMS if stage == "smk" else STAGE1_ARMS)
    alpha = cfg.get("r49_alpha")
    keys = install(arms55, alpha)
    for v_ in (hf_vol, res_vol):
        try:
            v_.reload()
        except Exception as e:  # noqa: BLE001
            print(f"volume reload skipped: {e!r}", flush=True)
    # ---- one model load for the whole container (Run 45's watchdog rule)
    spec = R2.MODELS[model_key]
    wd = None
    if cfg.get("load_kill"):
        import threading

        def _kill():
            print(f"load watchdog: model load exceeded {cfg['load_kill']}s, exiting", flush=True)
            os._exit(3)

        wd = threading.Timer(float(cfg["load_kill"]), _kill)
        wd.daemon = True
        wd.start()
    lm = JLM.LM(spec["model_id"])
    lens, lens_rev = R2._load_lens(*spec["jlens"])
    if wd is not None:
        wd.cancel()
    t_load = time.time() - t_start
    print(f"[{time.time() - t_start:7.1f}s] loaded {spec['model_id']} and lens {lens_rev} in {t_load:.0f}s", flush=True)
    # ---- Run 45's clean pass, unmodified, on the loaded model (all 77 items: Run 45's rows and batches)
    r45c = {}
    if cfg.get("r45_clean", True):
        real_LM, real_load, real_paths = JLM.LM, R2._load_lens, P45.PATHS
        JLM.LM = lambda model_id, *a, **k: lm
        R2._load_lens = lambda *a, **k: (lens, lens_rev)
        P45.PATHS = dict(real_paths, results=f"{RES55}/r45clean")
        try:
            r45c = P45._run45(model_key, f"{stage}{TAG}", {"steps": ["clean1"], "tag": ""}, hf_vol, res_vol)
        except Exception as e:  # noqa: BLE001
            import traceback

            r45c = {"error": traceback.format_exc()[-3000:]}
            print(f"r45 clean pass ERROR {e!r}", flush=True)
        finally:
            JLM.LM, R2._load_lens, P45.PATHS = real_LM, real_load, real_paths
        gc.collect()
        torch.cuda.empty_cache()
    t_pre = time.time() - t_start
    print(f"[{time.time() - t_start:7.1f}s] Run 45 clean pass done ({r45c.get('seconds', {}).get('clean1')}s clean1); errors "
          f"{r45c.get('error', '')[-300:] or r45c.get('errors')}", flush=True)
    r45_keep = {k: r45c.get(k) for k in ("clean1", "units", "unit_counts", "skips", "ids", "seconds", "rows45", "token_ids", "sha256",
                                         "items_f_sha256", "error", "errors", "load_s", "lens_rev", "versions")}
    # ---- Run 44's harness (Run 49's import), this run's hook, the preloaded model
    P44._R49_HOOK = make_hook(cfg, r45c)
    P44.PATHS = dict(P44.PATHS, results=f"{RES55}/h44")
    c2 = dict(cfg)
    c2["parts"] = "B"
    c2["tag"] = TAG
    c2.setdefault("text_parts", [])
    c2["t_max"] = float(cfg["t_max"]) - t_pre
    c2["t_hard"] = float(cfg["t_hard"]) - t_pre
    c2.pop("arms55", None)
    if stage == "smk":
        c2.setdefault("r55_ids", SMOKE_IDS)
    r = P44._run20(model_key, stage, c2, hf_vol, res_vol, preloaded={"lm": lm, "lens": (lens, lens_rev)})
    r["lw600_run"] = "run55"
    r55 = r.setdefault("r55", {})
    r55["arms"] = [{"label": P44.SPEC[k]["label"], "name": P44.SPEC[k]["name"], "spec": {x: P44.SPEC[k].get(x) for x in
                    ("mode", "band", "k", "kd", "mu", "seed", "alpha", "sets")}} for k in keys]
    r55["arms55_cfg"] = arms55
    r55["r45clean"] = r45_keep
    r55["t_load"] = t_load
    r55["t_pre"] = t_pre
    try:
        r55["codes"] = postprocess(r)
    except Exception as e:  # noqa: BLE001
        import traceback

        r55["codes_error"] = traceback.format_exc()[-2000:]
        print(f"postprocess ERROR {e!r}", flush=True)
    r["wall55_s"] = time.time() - t_start
    try:
        P44_R2 = R2
        P44_R2._save_json(Path(RES55) / "final" / model_key / f"{stage}{TAG}" / "results.json", r)
        res_vol.commit()
    except Exception as e:  # noqa: BLE001
        print(f"final save failed: {e!r}", flush=True)
    return r


MODAL_TIMEOUT_S = int(os.environ.get("LW600_T55P", "1150"))
SMOKE_TIMEOUT_S = int(os.environ.get("LW600_T55S", "480"))
STARTUP_TIMEOUT_S = 90
if modal is not None:
    app = modal.App(os.environ.get("LW600_APP55", "lw600-r55"))
    hf_vol = modal.Volume.from_name("jspace-hf-cache", create_if_missing=True)
    res_vol = modal.Volume.from_name("paperA-results", create_if_missing=True)
    _L = _HERE.parent
    _img = (
        modal.Image.debian_slim(python_version="3.11")
        .apt_install("git")
        .pip_install(
            "torch==2.15.0",
            "transformers==5.23.0",
            "huggingface_hub",
            "accelerate",
            "safetensors",
            "numpy",
            "scipy",
            "scikit-learn",
            "pyyaml",
        )
        .pip_install("git+https://github.com/anthropics/jacobian-lens.git")
        .pip_install("wordfreq==3.1.1")
        .env({"HF_HOME": "/cache/hf", "TOKENIZERS_PARALLELISM": "false", "PYTHONPATH": "/root/src"})
        .add_local_dir(str(V1 / "src" / "jsp"), "/root/src/jsp")
        .add_local_file(str(WS / "references" / "jspace-preference-v1" / "data" / "taskpool.json"), "/root/data/taskpool.json")
    )
    for _f in ("lesion_formats.py", "lesion_answers.py", "lesion_anomia.py", "run9c_lesion.py", "run9d_lesion.py", "run16_mhanomia.py",
               "run19_ll_operator.py", "run20_chatmu.py", "run24_probe.py", "run25_probe.py", "run26_probe.py", "run27_probe.py", "run30_probe.py",
               "run35_probe.py", "run43_probe.py", "run44_probe.py", "run45_probe.py", "run49_probe.py"):
        _img = _img.add_local_file(str(_L / _f), f"{CODE}/{_f}")
    for _f in ("anomia_items_v1.json", "run9a_fictional_v1.json", "run16_items_v1.json", "run20c_th_keep.json", "run24_items_v1.json",
               "run49_items_v1.json", "run55_units_v1.json"):
        _img = _img.add_local_file(str(_L / "data" / _f), f"/root/lw600_items/{_f}")
    SECRETS = [modal.Secret.from_name("huggingface-secret")]
    _KW = dict(image=_img, gpu="H100", volumes={"/cache": hf_vol, "/results": res_vol}, secrets=SECRETS, startup_timeout=STARTUP_TIMEOUT_S,
               memory=98304, cpu=8, scaledown_window=2)

    @app.function(timeout=MODAL_TIMEOUT_S, **_KW)
    def run55(model_key: str, stage: str, cfg_json: str = "{}") -> dict:
        """Run 55 production (stage 1, or stage 2 with the cfg's arm entries)"""
        out = _run55(model_key, stage, json.loads(cfg_json or "{}"), hf_vol, res_vol)
        out["modal_timeout_s"] = MODAL_TIMEOUT_S
        return out

    @app.function(timeout=SMOKE_TIMEOUT_S, **_KW)
    def run55_smoke(model_key: str, stage: str, cfg_json: str = "{}") -> dict:
        """Run 55 smoke: Run 45's clean pass (77 items), INTACT and HEAVY on 10 items, every reader, the HEAVY anchor (153)"""
        out = _run55(model_key, stage, json.loads(cfg_json or "{}"), hf_vol, res_vol)
        out["modal_timeout_s"] = SMOKE_TIMEOUT_S
        return out
