"""lw600 Run 36: a confirmatory repeat, on HELD-OUT items, of Run 35's PXN arm (Part 1) and Run 33's every-description-token interchange arms
(Part 2). Qwen3.6-27B, Gurnee et al.'s J-lens (neuronpedia qwen-n1000). App lw600-r36, function run36, one call per part (stage p1, p2).
Pre-registered in LW600_prereg_run36.md (binding).

Items: the 43 Part F items of data/run24_items_v1.json that are not in Run 25's E_IDS (HELD_OUT below; every one builds in both harnesses,
checked by run36_cputest.py). The gate (clean model, chat, relation 1: the bridge report names B, prod1 says f(B), the lettered choice picks
f(B) in both orders) is applied by run36_analyze.py for Part 1 and in the donor step for Part 2 (with the clean donor of Run 33).

Part 1 (stage p1): run35_probe._run35, IMPORTED AND CALLED UNCHANGED, with cfg ids = HELD_OUT and steps clean, PXN|24-59, PXN|24-39, PX|24-59
(Run 30's PX operator compiled from run30_probe.py, Run 35's position sets, Run 30's rows in Run 30's batches, Run 25's entity choice). Its
results path is redirected under /lw600/run36/p1/ (run35_probe.PATHS["results"] set to /results/lw600/run36/p1), so nothing is written under
Run 35's folder.
Part 2 (stage p2): _part2 below is run33_probe._run33's source with exactly these changes (run36_test.py checks the text against
run33_probe.py): its name and results path (/lw600/run36/...); the kept pairs = Run 36's recipient gate AND Run 33's clean donor (with the
reasons of every drop); the comparators' dimension matched per layer on EVERY description token (the aligned deltas of Run 33's -all arms,
pooled over the kept pairs' reader prompts) instead of the last token, for LL / EMB lists and for the PCA curve (the PCA directions are still
fit on the other kept pairs' last-token deltas, as in Run 33: an every-token fit would need a [~3000 x ~3000] eigendecomposition per item and
layer); the all-token shares of the comparators and of S-noA logged. Steps: clean, donor, S, M, FULL-all, J-all, C-all, M-LL-all, M-EMB-all,
M-PCA-all, J-noA-all. The arms' targets, S, S-noA, the alignment and the comparator constructions are Run 33's code.
"""
from __future__ import annotations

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
POOL_REL = "references/jspace-preference-v1/data/taskpool.json"
ITEMS_F_REL = "experiments/lw600/data/run24_items_v1.json"
CODE = "/root/lw600_code"
PATHS = {"items_f": "/root/lw600_items/run24_items_v1.json", "pool": "/root/data/taskpool.json", "results": "/results"}
H100_USD_PER_HOUR = 3.95
APP = "lw600-r36"
T_MAX, T_HARD, MODAL_TIMEOUT_S, STARTUP_TIMEOUT_S = 480.0, 530.0, 600, 90
HELD_OUT = ["pf_country_france", "pf_country_egypt", "pf_country_brazil", "pf_country_germany", "pf_country_portugal", "pf_country_netherlands",
            "pf_country_sweden", "pf_country_thailand", "pf_country_vietnam", "pf_country_poland", "pf_country_austria", "pf_country_hungary",
            "pf_country_finland", "pf_country_chile", "pf_country_colombia", "pf_country_jordan", "pf_country_iceland", "pf_city_rome", "pf_city_paris",
            "pf_element_oxygen", "pf_city_london", "pf_person_shakespeare", "pf_city_berlin", "pf_element_helium", "pf_city_vienna", "pf_element_carbon",
            "pf_city_prague", "pf_city_lisbon", "pf_person_columbus", "pf_city_budapest", "pf_city_warsaw", "pf_city_moscow", "pf_element_silver",
            "pf_person_edison", "pf_city_dublin", "pf_element_neon", "pf_person_lenin", "pf_city_cairo", "pf_person_dickens", "pf_city_baghdad",
            "pf_person_bach", "pf_city_montreal", "pf_city_delhi"]  # the items file's order, minus Run 25's E_IDS
P1_STEPS = ["clean", "PXN|24-59", "PXN|24-39", "PX|24-59"]
P2_STEPS = ["clean", "donor", "S", "M", "FULL-all", "J-all", "C-all", "M-LL-all", "M-EMB-all", "M-PCA-all", "J-noA-all"]


def _mod(name: str):
    d = CODE if os.path.isdir(CODE) else str(_HERE.parent)
    if d not in sys.path:
        sys.path.insert(0, d)
    real = sys.modules.get("modal")
    sys.modules["modal"] = None
    try:
        import importlib

        return importlib.import_module(name)
    finally:
        if real is not None:
            sys.modules["modal"] = real
        else:
            sys.modules.pop("modal", None)


_P33 = _mod("run33_probe")
ARM, BAND, WSB, PC_NAMES, K_TOK, K_PCA, EM_TOL, SP_K, SMOKE_N, NB_CHUNK, STEPS, _imp = (
    _P33.ARM, _P33.BAND, _P33.WSB, _P33.PC_NAMES, _P33.K_TOK, _P33.K_PCA, _P33.EM_TOL, _P33.SP_K, _P33.SMOKE_N, _P33.NB_CHUNK, _P33.STEPS, _P33._imp)


def _part1(model_key: str, cfg: dict, hf_vol, res_vol) -> dict:
    """Run 35's _run35, unchanged, on the held-out items (results redirected under /lw600/run36/p1/)"""
    P35 = _mod("run35_probe")
    P35.PATHS["results"] = str(Path(PATHS["results"]) / "lw600" / "run36" / "p1")
    c = {"ids": HELD_OUT, "steps": P1_STEPS, **cfg}
    r = P35._run35(model_key, "run", c, hf_vol, res_vol)
    r["run36"] = {"part": 1, "ids": c["ids"], "steps": c["steps"], "results_root": P35.PATHS["results"]}
    return r


# >>> run33_probe._run33 with the changes listed in the docstring (run36_test.py checks every other line)
def _part2(model_key: str, stage: str, cfg: dict, hf_vol, res_vol) -> dict:
    import hashlib

    import numpy as np
    import torch
    import transformers
    from jsp import tasks as T
    from jsp.ctx import token_batches
    from jsp.lens import LensOps
    from jsp.lm import LM, Batch

    P25, P26, P27, P28, P28B, P29 = _imp()
    R2, R20, LLOP, R16 = P25._mods()
    torch.set_grad_enabled(False)
    t_start = time.time()
    spec = R2.MODELS[model_key]
    smoke = stage == "smoke"
    tag = str(cfg.get("tag", ""))
    t_max = float(cfg.get("t_max", T_MAX))
    t_hard = float(cfg.get("t_hard", T_HARD))
    steps = list(STEPS if cfg.get("steps") is None else cfg["steps"])
    k_tok = int(cfg.get("k_tok", K_TOK))
    k_pca = int(cfg.get("k_pca", K_PCA))
    out_path = Path(PATHS["results"]) / "lw600" / "run36" / model_key / f"{stage}{tag}" / "results.json"
    log_lines: list = []
    D_LAYERS, F_MAX_NEW, E_ROWS, D_ROWS = P25.D_LAYERS, P25.F_MAX_NEW, P25.E_ROWS, P25.D_ROWS
    BRF_Q, STATE_Q, REC_Q, ENT_Q = P25.BRF_Q, P25.STATE_Q, P25.REC_Q, P25.ENT_Q
    first_words, code_prod, sig6 = P25.first_words, P25.code_prod, P25.sig6

    def log(msg: str) -> None:
        line = f"[{time.time() - t_start:7.1f}s] {msg}"
        print(line, flush=True)
        log_lines.append(line)

    for v_ in (hf_vol, res_vol):
        try:
            v_.reload()
        except Exception as e:  # noqa: BLE001
            print(f"volume reload skipped: {e!r}", flush=True)
    wd = None
    if cfg.get("load_kill"):
        import threading

        def _kill():
            print(f"load watchdog: model load exceeded {cfg['load_kill']}s, exiting", flush=True)
            os._exit(3)

        wd = threading.Timer(float(cfg["load_kill"]), _kill)
        wd.daemon = True
        wd.start()
    lm = LM(spec["model_id"])
    lens, lens_rev = R2._load_lens(*spec["jlens"])
    if wd is not None:
        wd.cancel()
    t_load = time.time() - t_start
    lens_layers = sorted(int(l) for l in lens.jacobians)
    if any(l not in lens_layers for l in WSB):
        raise RuntimeError(f"lens has no Jacobian at layers {[l for l in WSB if l not in lens_layers]}")
    ops = LensOps(lm, lens, cache_layers=4)
    dev, D = lm.device, lm.d_model
    tok = lm.tok
    pad_id = int(tok.pad_token_id)
    eos = {int(tok.eos_token_id), int(T.eot_token_id(lm))}
    AB = {"A": R2._single_ids(lm, ["A", " A"]), "B": R2._single_ids(lm, ["B", " B"])}
    ABI = sorted(set(AB["A"]) | set(AB["B"]))
    valid = ops.valid

    result = {"lw600": "run36_probe/part2", "model_key": model_key, "model_id": spec["model_id"], "lens_rev": lens_rev, "stage": stage, "tag": tag, "cfg": cfg,
              "t_max": t_max, "t_hard": t_hard, "load_s": t_load, "d_model": int(D), "n_layers": int(lm.n_layers), "steps": steps,
              "arms_spec": {k: {kk: (vv if kk != "layers" else [vv[0], vv[-1]]) for kk, vv in v.items()} for k, v in ARM.items()},
              "sha256": {n: hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest() for n, m in (("run25_probe", P25), ("run26_probe", P26),
                                                                                                  ("run27_probe", P27), ("run28_probe", P28),
                                                                                                  ("run28b_probe", P28B), ("run29_probe", P29))},
              "checks": {}, "seconds": {}, "skipped": [], "log": log_lines, "clean25": {}, "clean": {}, "donor": {}, "conds": {}, "diag": {},
              "energy": {}, "dims": {}, "versions": {"torch": torch.__version__, "transformers": transformers.__version__}}

    def save() -> None:
        result["wall_s"] = time.time() - t_start
        result["usd_est"] = result["wall_s"] / 3600 * H100_USD_PER_HOUR
        R2._save_json(out_path, result)
        try:
            res_vol.commit()
        except Exception as e:  # noqa: BLE001
            print(f"res_vol.commit failed: {e!r}", flush=True)

    # ---------------------------------------------------------------- items and Run 25's rows (its code, its batches)
    FRAW = Path(PATHS["items_f"]).read_bytes()
    result["items_f_sha256"] = hashlib.sha256(FRAW).hexdigest()
    allit = json.loads(FRAW)["items"]
    by_id = {it["id"]: it for it in allit}
    by_bridge: dict = {}
    for it in allit:
        by_bridge.setdefault(it["bridge"], it)
    ids = list(cfg.get("ids") or P25.E_IDS)
    if smoke:
        n_s = int(cfg.get("smoke_n", SMOKE_N))
        ids = [i for g_ in ("country", "noncountry") for i in [x for x in ids if by_id[x]["group"] == g_][:n_s]]
    items = [by_id[i] for i in ids]
    ROWS: list = []
    INFO: list = []
    dkeys: list = []
    UPOS, ATOM, DMV, AJD, PATCHV, CL2 = {}, {}, {}, {}, {}, {}
    ns = {"torch": torch, "time": time, "Batch": Batch, "token_batches": token_batches, "lm": lm, "tok": tok, "dev": dev, "pad_id": pad_id,
          "eos": eos, "AB": AB, "ABI": ABI, "R2": R2, "t_start": t_start, "ROWS": ROWS, "INFO": INFO, "items": items, "UPOS": UPOS, "ATOM": ATOM,
          "LLA": None, "rnd_pair": None, "DMV": DMV, "AJD": AJD, "PATCHV": PATCHV, "CL2": CL2, "dkeys": dkeys, "result": result,
          "D_LAYERS": D_LAYERS, "desc_span": P25.desc_span, "equal_dose": P25.equal_dose, "sig6": P25.sig6}
    F = P27.r25_closures(ns, names=tuple(P27.R25_FUNCS) + ("surface_whole", "coord_obs"))
    one, firsts, cloze_fixed, enc_ids, span_pos, split_shared, fx, add_row = (F[k] for k in ("one", "firsts", "cloze_fixed", "enc_ids", "span_pos",
                                                                                                "split_shared", "fx", "add_row"))
    batch_of, run_rows, row_tensors, patch_sources, d_builder, surface_whole, coord_obs = (
        F[k] for k in ("batch_of", "run_rows", "row_tensors", "patch_sources", "d_builder", "surface_whole", "coord_obs"))

    # >>> verbatim from run25_probe.py lines 382-417 (inside run25_probe._run25), unchanged
    for n_, it in enumerate(items):
        desc = it["desc"]
        D_ = desc[:1].upper() + desc[1:]
        bfirst, bpfirst = split_shared(firsts([it["bridge"]] + list(it["bridge_accept"])), firsts([it["bp"]] + list(it["bp_accept"])))
        cp_it = by_bridge.get(it["nb_cp"])
        cpw = [it["nb_cp"]] + (list(cp_it["bridge_accept"]) if cp_it else [])
        cpfirst = [t for t in firsts(cpw) if t not in set(bfirst) | set(bpfirst)]
        sB, sBp = first_words(R20, [it["bridge"]] + list(it["bridge_accept"])), first_words(R20, [it["bp"]] + list(it["bp_accept"]))
        info = {"id": it["id"], "group": it["group"], "category": it["category"], "bridge": it["bridge"], "bp": it["bp"], "C": it["nb_c"],
                "Cp": it["nb_cp"], "tB": one(it["bridge"]), "tBp": one(it["bp"]), "tC": one(it["nb_c"]), "tCp": one(it["nb_cp"]), "bfirst": bfirst,
                "bpfirst": bpfirst, "cpfirst": cpfirst, "sets_br": {"fBp": set(), "fB": set(), "Bp": sBp, "B": sB}, "rel": [], "cp_item": cp_it["id"] if cp_it else None}
        if not (bfirst and bpfirst):
            raise RuntimeError(f"{it['id']}: empty bridge first-token set")
        crel = {r_["rel"]: r_ for r_ in (cp_it or {}).get("relations", [])}
        for rel in it["relations"]:
            g_, p_ = split_shared(firsts([rel["answer"]] + list(rel["accept"])), firsts([rel["fbp"]] + list(rel["fbp_accept"])))
            cr = crel.get(rel["rel"])
            fcw = [rel["fc"]] + ([cr["answer"]] + list(cr["accept"]) if cr else [])
            c_ = [t for t in firsts(fcw) if t not in set(g_) | set(p_)]
            info["rel"].append({"gfirst": g_, "pfirst": p_, "cfirst": c_, "fc_words": sorted(first_words(R20, fcw)),
                                "sets": {"fBp": first_words(R20, [rel["fbp"]] + list(rel["fbp_accept"])), "fB": first_words(R20, [rel["answer"]] + list(rel["accept"])),
                                         "Bp": sBp, "B": sB}})
        rows = {"br|raw": add_row(n_, "br|raw", "fbr", cloze_fixed("Fact: " + D_ + " is", it["bridge"])[0], "raw", desc=desc),
                "br|chat": add_row(n_, "br|chat", "fbr", lm.chat(BRF_Q.format(desc=desc)), "chat", desc=desc)}
        for r, rel in enumerate(it["relations"]):
            rows[f"prod{r + 1}|raw"] = add_row(n_, f"prod{r + 1}|raw", "fprod", cloze_fixed("Fact: " + fx(rel["raw"], desc), rel["answer"])[0], "raw", desc=desc, rel=r)
            rows[f"prod{r + 1}|chat"] = add_row(n_, f"prod{r + 1}|chat", "fprod", lm.chat(STATE_Q.format(q=fx(rel["q"], desc))), "chat", desc=desc, rel=r)
        r1 = it["relations"][0]
        q1 = fx(r1["q"], desc)
        for order in (0, 1):
            x, y = (r1["answer"], r1["fbp"]) if order == 0 else (r1["fbp"], r1["answer"])
            rows[f"ch{order}|chat"] = add_row(n_, f"ch{order}|chat", "fch", lm.chat(REC_Q.format(q=q1, x=x, y=y)), "chat", order=order, desc=desc)
            ex, ey = (it["bridge"], it["bp"]) if order == 0 else (it["bp"], it["bridge"])
            rows[f"ent{order}|chat"] = add_row(n_, f"ent{order}|chat", "fent", lm.chat(ENT_Q.format(desc=desc, x=ex, y=ey)), "chat", order=order, desc=desc)
        info["rows"] = rows
        INFO.append(info)
    # <<< verbatim
    ekeys = [INFO[n_]["rows"][k] for n_ in range(len(INFO)) for k in E_ROWS]
    ckeys = ekeys + [INFO[n_]["rows"][k] for n_ in range(len(INFO)) for k in ("ent0|chat", "ent1|chat")]  # Run 25's clean pass
    dkeys.extend(INFO[n_]["rows"][k] for n_ in range(len(INFO)) for k in D_ROWS)  # Run 25's Part D rows
    # Run 27's prodcand1 rows (chat), then the donor copies of every reader row (B's description -> B''s)
    pckeys = []
    for n_, it in enumerate(items):
        r1 = it["relations"][0]
        q1 = fx(r1["q"], it["desc"])
        for order in (0, 1):
            x, y = (r1["answer"], r1["fbp"]) if order == 0 else (r1["fbp"], r1["answer"])
            k_ = add_row(n_, f"pc{order}|chat", "fprod", lm.chat(STATE_Q.format(q=q1) + P27.PC_CHAT.format(x=x, y=y)), "chat", order=order, desc=it["desc"], rel=0)
            INFO[n_]["rows"][f"pc{order}|chat"] = k_
            pckeys.append(k_)
    READ_NAMES = D_ROWS + PC_NAMES
    DONOR: dict = {}  # recipient row key -> donor row key
    ddkeys, dpkeys = [], []
    for n_, it in enumerate(items):
        dit = by_bridge.get(it["bp"])
        if dit is None:
            raise RuntimeError(f"{it['id']}: no Part F item has bridge {it['bp']!r} (no donor description)")
        INFO[n_]["donor_id"], INFO[n_]["donor_desc"] = dit["id"], dit["desc"]
        INFO[n_]["drows"] = {}
        for nm_ in READ_NAMES:
            r = ROWS[INFO[n_]["rows"][nm_]]
            i0 = r["text"].lower().rfind(it["desc"].lower())
            dd = dit["desc"]
            if r["text"][i0 : i0 + 1].isupper():
                dd = dd[:1].upper() + dd[1:]
            k_ = add_row(n_, "D|" + nm_, r["kind"], r["text"][:i0] + dd + r["text"][i0 + len(it["desc"]):], r["fmt"], order=r["order"], desc=dit["desc"], rel=r["rel"])
            DONOR[r["key"]] = k_
            INFO[n_]["drows"][nm_] = k_
            (dpkeys if nm_ in PC_NAMES else ddkeys).append(k_)
    rkeys = dkeys + pckeys  # every recipient reader row
    result.update({"ids": ids, "n": len(items), "groups": {inf["id"]: [inf["group"], inf["category"]] for inf in INFO},
                   "donor": {}, "donor_of": {inf["id"]: [inf["donor_id"], inf["donor_desc"]] for inf in INFO},
                   "rows": {str(r["key"]): {"item": INFO[r["item"]]["id"], "name": r["name"], "n_desc": len(r["desc"]), "n_ids": len(r["ids"])} for r in ROWS},
                   "examples": {k: ROWS[v]["text"] for k, v in list(INFO[0]["rows"].items()) + [("D|" + a, b) for a, b in INFO[0]["drows"].items()]} if INFO else {}})
    log(f"loaded {model_key} lens {lens_rev} in {t_load:.0f}s; {len(items)} items; Run 25's clean rows {len(ckeys)}, Part D rows {len(dkeys)}, prodcand1 rows "
        f"{len(pckeys)}, donor rows {len(ddkeys) + len(dpkeys)}; steps {steps}")
    save()
    if cfg.get("rows_only"):
        result["done"] = True
        save()
        return json.loads(json.dumps(result, default=lambda o: o.item() if hasattr(o, "item") else (o.tolist() if hasattr(o, "tolist") else str(o))))

    # ---------------------------------------------------------------- atoms (Run 25's table), FGEN
    uid = sorted({INFO[n_][k] for n_ in range(len(INFO)) for k in ("tB", "tBp", "tC", "tCp")})
    UPOS.update({t: j for j, t in enumerate(uid)})
    uid_t = torch.as_tensor(uid, device=dev)
    ATOM.update({l: ops.atoms(l, uid_t).float().contiguous() for l in WSB})
    # >>> verbatim from run25_probe.py lines 561-561 (inside run25_probe._run25), unchanged
    FGEN = {k_: (F_MAX_NEW, lambda txt, r: R20.state_done(txt, 1)) for k_ in ("fbr", "fprod")}
    # <<< verbatim

    def rec_of(o: dict, n_: int, which: str = "rows") -> dict:
        info = INFO[n_]
        R_ = info[which]
        rec = {}

        def g(nm_):
            k = R_.get(nm_)
            return o.get(k) if k is not None else None

        b = g("br|chat")
        if b:
            rec["br|chat"] = {"code": code_prod(R20, b.get("text", ""), info["sets_br"]), "lo": b["lo"], "text": b.get("text", ""), "stop": b.get("stop")}
        for r in range(3):
            p = g(f"prod{r + 1}|chat")
            if p:
                rec[f"prod{r + 1}|chat"] = {"code": code_prod(R20, p.get("text", ""), info["rel"][r]["sets"]), "lo": p["lo"], "lo_c": p.get("lo_c"),
                                            "text": p.get("text", ""), "stop": p.get("stop")}
        pcs = [g(f"pc{q}|chat") for q in (0, 1)]
        if all(pcs):
            rec["prodcand1|chat"] = {"code": [code_prod(R20, p.get("text", ""), info["rel"][0]["sets"]) for p in pcs], "lo": [p["lo"] for p in pcs],
                                     "text": [p.get("text", "") for p in pcs], "stop": [p.get("stop") for p in pcs]}
        for nm_, key in (("ch", "choice1|chat"), ("ent", "entity|chat")):
            zs = [g(f"{nm_}{q}|chat") for q in (0, 1)]
            if all(zs):
                rec[key] = {"z": [z["z"] for z in zs], "mass": [z["mass"] for z in zs], "top_s": [tok.decode([z["top"]]) for z in zs]}
        return rec

    # ---------------------------------------------------------------- captures (clean recipient h, clean donor h')
    HL: dict = {}  # (row key, layer) -> residual at the last description token, layers 24-59 (bf16, as computed)
    HA: dict = {}  # (row key, layer) -> residual at every description token, layers 24-39

    def cap_builder(rows_, b, step):
        if step != 0:
            return []
        Tn = b.ids.shape[1]
        jj = torch.arange(len(rows_), device=dev)
        pp = torch.as_tensor([r["desc"][-1] for r in rows_], device=dev)

        def obs(l):
            def fn(resid):
                if resid.shape[1] != Tn:
                    return resid
                hl = resid[jj, pp].detach().clone()
                for j, r in enumerate(rows_):
                    HL[(r["key"], l)] = hl[j]
                    if l in BAND:
                        HA[(r["key"], l)] = resid[j, r["desc"]].detach().clone()
                return resid

            return fn

        return [(l, obs(l)) for l in WSB]

    def stop_check(o, keys, name):
        if any(o[k].get("stop") == "t_hard" for k in keys if "stop" in o[k]):
            result["skipped"].append([name, "generation steps after t_hard"])

    def run_clean25() -> None:
        """Run 25's clean pass exactly (its ckeys, its batches): CL2 for the complement patch; the records against Run 25's clean pass"""
        t0 = time.time()

        def b25(rows_, b, step):
            if step != 0:
                return []
            idx = row_tensors(rows_)
            return [(l, coord_obs(l, rows_, b.ids.shape[1], idx)) for l in D_LAYERS]

        o = run_rows(ckeys, b25, gen=FGEN, deadline=t_hard)
        result["clean25"] = {INFO[n_]["id"]: rec_of(o, n_) for n_ in range(len(INFO))}
        stop_check(o, ckeys, "clean25")
        result["seconds"]["clean25"] = time.time() - t0
        log(f"clean25 (Run 25's clean pass, {len(ckeys)} prompts, {time.time() - t0:.0f}s): CL2 for {len(CL2)} (row, layer)")
        save()

    def run_clean() -> None:
        t0 = time.time()
        o = run_rows(dkeys, cap_builder, gen=FGEN, deadline=t_hard)
        o.update(run_rows(pckeys, cap_builder, gen=FGEN, deadline=t_hard))
        result["clean"] = {INFO[n_]["id"]: rec_of(o, n_) for n_ in range(len(INFO))}
        stop_check(o, rkeys, "clean")
        cl = result["clean"]
        ok = {k: int(sum(v)) for k, v in {"prod1 f(B)": [cl[i]["prod1|chat"]["code"] == "fB" for i in cl], "br B": [cl[i]["br|chat"]["code"] == "B" for i in cl],
                                          "choice f(B) both orders": [cl[i]["choice1|chat"]["z"][0] > 0 > cl[i]["choice1|chat"]["z"][1] for i in cl],
                                          "entity B both orders": [cl[i]["entity|chat"]["z"][0] > 0 > cl[i]["entity|chat"]["z"][1] for i in cl]}.items()}
        result["checks"]["clean_recipient"] = ok
        result["seconds"]["clean"] = time.time() - t0
        log(f"clean recipient (Run 25's Part D batches + prodcand1, {time.time() - t0:.0f}s): {ok} of {len(cl)}")
        save()

    def run_donor() -> None:
        t0 = time.time()
        o = run_rows(ddkeys, cap_builder, gen=FGEN, deadline=t_hard)
        o.update(run_rows(dpkeys, cap_builder, gen=FGEN, deadline=t_hard))
        result["donor"] = {INFO[n_]["id"]: rec_of(o, n_, "drows") for n_ in range(len(INFO))}
        stop_check(o, ddkeys + dpkeys, "donor")
        dn = result["donor"]
        cl = result["clean"]  # Run 36: the recipient gate (chat, relation 1) and the clean donor
        why = {i: [w for w, ok in (("recipient bridge report not B", cl[i]["br|chat"]["code"] == "B"), ("recipient prod1 not f(B)", cl[i]["prod1|chat"]["code"] == "fB"),
                                   ("recipient choice1 not f(B) in both orders", cl[i]["choice1|chat"]["z"][0] > 0 > cl[i]["choice1|chat"]["z"][1]),
                                   ("donor bridge report not B'", dn[i]["br|chat"]["code"] == "Bp"), ("donor prod1 not f(B')", dn[i]["prod1|chat"]["code"] == "fBp")) if not ok]
               for i in ids}
        kept = [i for i in ids if not why[i]]
        result["kept"] = kept
        result["dropped"] = {i: {"why": why[i], "br": dn[i]["br|chat"]["code"], "br_text": dn[i]["br|chat"]["text"], "prod1": dn[i]["prod1|chat"]["code"],
                                 "prod1_text": dn[i]["prod1|chat"]["text"], "r_br": cl[i]["br|chat"]["text"], "r_prod1": cl[i]["prod1|chat"]["text"],
                                 "r_choice_z": cl[i]["choice1|chat"]["z"]} for i in ids if i not in kept}
        result["seconds"]["donor"] = time.time() - t0
        log(f"donor (clean, {time.time() - t0:.0f}s): kept {len(kept)} of {len(ids)} pairs (Run 36's recipient gate and the clean donor); dropped "
            f"{result['dropped']}")
        save()

    # ---------------------------------------------------------------- the set operator
    TG: dict = {}  # (row key, layer) -> target [n_pos, D] float32 for the current arm

    def set_builder(layers, alltok: bool, diag: dict):
        def build(rows_, b, step):
            Tn = b.ids.shape[1]
            eds = []
            for l in layers:
                jj, pp, V, own = [], [], [], []
                for j, r in enumerate(rows_):
                    ps = list(r["desc"]) if alltok else [r["desc"][-1]]
                    t_ = TG[(r["key"], l)]
                    if t_.shape[0] != len(ps):
                        raise RuntimeError(f"target of row {r['key']} at layer {l}: {t_.shape[0]} positions, expected {len(ps)}")
                    jj += [j] * len(ps)
                    pp += ps
                    V.append(t_)
                    own += [j] * len(ps)
                jt, pt, Vt = torch.as_tensor(jj, device=dev), torch.as_tensor(pp, device=dev), torch.cat(V).to(dev)
                ow = torch.as_tensor(own, device=dev)

                def fn(resid, jt=jt, pt=pt, Vt=Vt, ow=ow, l=l, dg=(diag if step == 0 else None)):
                    if resid.shape[1] != Tn:
                        return resid
                    if dg is not None:
                        h0 = resid[jt, pt].float()
                        rr = (Vt - h0).norm(dim=-1) / h0.norm(dim=-1).clamp_min(1e-9)
                        for j, r in enumerate(rows_):
                            pm = ow == j
                            dg.setdefault(str(r["key"]), {})[str(l)] = [sig6(rr[pm].mean()), int(pm.sum())]
                    out_ = resid.clone()
                    out_[jt, pt] = Vt.to(resid.dtype)
                    return out_

                eds.append((l, fn))
            return eds

        return build

    # ---------------------------------------------------------------- S: the two entities' J neighbourhoods; projections of the deltas
    PJ: dict = {}  # (row key, layer) -> P_S delta (last description token), layers 24-59
    PN: dict = {}  # (row key, layer) -> P_{S-noA} delta, 24-39
    PA: dict = {}  # (row key, layer) -> P_S (h'_{align} - h) at every description token, 24-39
    P2: dict = {}  # (row key, layer) -> projection on the plane of the two lens vectors, 24-39
    PM: dict = {"LL": {}, "EMB": {}, "PCA": {}}
    PNA: dict = {}  # (row key, layer) -> P_{S-noA} of the aligned deltas at every description token, 24-39
    PMA: dict = {"LL": {}, "EMB": {}, "PCA": {}}  # the same for the comparators
    PSP: dict = {}
    SH: dict = {}  # S's pooled share by layer (the comparators' target)

    def delta(key, l):
        return HL[(DONOR[key], l)].float() - HL[(key, l)].float()

    def delta_all(key, l):
        """h'_{align(t)} - h_t at every description token t of the recipient (Part N's alignment)"""
        hr, hd = HA[(key, l)].float(), HA[(DONOR[key], l)].float()
        return hd[P25.align_idx(hr.shape[0], hd.shape[0])] - hr

    def kept_rows():
        """the kept pairs' reader rows (the population of the energy shares, the comparators' matching and the PCA fit); with fewer than 2
        kept pairs every item's rows (logged)"""
        kp = set(result.get("kept") or [])
        if len(kp) < 2:
            result["energy_population"] = "all items (fewer than 2 kept pairs)"
            kp = set(ids)
        return [k for k in rkeys if INFO[ROWS[k]["item"]]["id"] in kp]

    def pooled(proj: dict, l: int, keys) -> float:
        num = sum(float(proj[(k, l)].double().pow(2).sum()) for k in keys)
        den = sum(float(delta(k, l).double().pow(2).sum()) for k in keys)
        return num / den if den > 0 else float("nan")

    def s_setup() -> None:
        t0 = time.time()
        N = len(INFO)
        S_E, OKE = [], []
        for inf in INFO:
            sb = ([inf["tB"]] + [t for t in surface_whole(inf["bridge"]) if t != inf["tB"]])[: P25.SURF_MAX]
            sbp = ([inf["tBp"]] + [t for t in surface_whole(inf["bp"]) if t != inf["tBp"]])[: P25.SURF_MAX]
            S_E.append((sb, sbp))
            pair = []
            for e_i in (0, 1):
                m_ = valid.clone()
                lo_ = sorted(set(S_E[-1][1 - e_i]) - set(S_E[-1][e_i]))
                if lo_:
                    m_[torch.as_tensor(lo_, device=dev)] = False
                pair.append(m_)
            OKE.append(pair)
            rel = items[INFO.index(inf)]["relations"][0]
            inf["ans"] = sorted({t for p in [rel["answer"]] + list(rel["accept"]) + [rel["fbp"]] + list(rel["fbp_accept"]) for t in whole_forms(p)})
        result["S_E_ids"] = [[list(a), list(b_)] for a, b_ in S_E]
        own_all = [t for n_ in range(N) for e_i in (0, 1) for t in S_E[n_][e_i]]
        off, o_ = {}, 0
        for n_ in range(N):
            for e_i in (0, 1):
                off[(n_, e_i)] = (o_, o_ + len(S_E[n_][e_i]))
                o_ += len(S_E[n_][e_i])
        ct = torch.as_tensor(own_all, device=dev)
        rows_of = {n_: [k for k in rkeys if ROWS[k]["item"] == n_] for n_ in range(N)}
        dims = {"tau_n": {}, "union": {}, "rank": {}, "noA_removed": {}, "noA_rank": {}, "answer_left": {}}
        for l in WSB:
            Jl = ops.J(l)
            U = ops.atoms(l, ct).float()
            cos = torch.empty(len(own_all), ops.V, device=dev, dtype=torch.float32)
            norms = ops.atom_norms(l)
            for s in range(0, ops.V, NB_CHUNK):
                A_ = (ops.W[s : s + NB_CHUNK].float() * ops.g) @ Jl
                cos[:, s : s + NB_CHUNK] = (U @ A_.T) / norms[s : s + NB_CHUNK][None, :]
                del A_
            unions = []
            for n_ in range(N):
                u_ = []
                for e_i in (0, 1):
                    a0, a1 = off[(n_, e_i)]
                    cr = cos[a0:a1]
                    nb = P26.pick_neighbours(cr[0], cr.max(0).values, OKE[n_][e_i], S_E[n_][e_i], ks=(1,))
                    dims["tau_n"].setdefault(INFO[n_]["id"], {}).setdefault(str(l), []).append([nb["n_tau_all"], len(nb["tau"])])
                    u_ += [t for t in nb["tau"] if t not in u_]
                unions.append(u_)
            del cos
            kmax = max(len(x) for x in unions)
            A = torch.zeros(N, kmax, D, dtype=torch.float32, device=dev)
            flat = ops.atoms(l, torch.as_tensor([t for x in unions for t in x], device=dev)).float()
            o2 = 0
            for n_, x in enumerate(unions):
                A[n_, : len(x)] = flat[o2 : o2 + len(x)]
                o2 += len(x)
            del flat
            Ad = A.double()
            lam, W = torch.linalg.eigh(Ad @ Ad.transpose(1, 2))
            Q, rk = P26.basis_from_eig(A, lam, W)
            del A, Ad, lam, W
            dims["union"][str(l)] = [len(x) for x in unions]
            dims["rank"][str(l)] = rk
            if l in BAND:
                QN = torch.zeros_like(Q)
                rem_, rkn, left = [], [], []
                for n_, inf in enumerate(INFO):
                    Qn = Q[n_].double()
                    Aa = ops.atoms(l, torch.as_tensor(inf["ans"], dtype=torch.long, device=dev)).double() if inf["ans"] else torch.zeros(0, D, dtype=torch.float64, device=dev)
                    E, m = P29.perp_coords(Qn @ Aa.T, Qn.norm(dim=-1) > 0.5)
                    Qp = E.T @ Qn
                    QN[n_, : Qp.shape[0]] = Qp.float()
                    rem_.append(int(m))
                    rkn.append(int(Qp.shape[0]))
                    left.append(float((Aa.float() @ QN[n_, : Qp.shape[0]].T).norm(dim=-1).max()) if inf["ans"] and Qp.shape[0] else 0.0)
                dims["noA_removed"][str(l)], dims["noA_rank"][str(l)], dims["answer_left"][str(l)] = rem_, rkn, left
                uB = ATOM[l][torch.as_tensor([UPOS[inf["tB"]] for inf in INFO], device=dev)]
                uBp = ATOM[l][torch.as_tensor([UPOS[inf["tBp"]] for inf in INFO], device=dev)]
                Q2, _ = torch.linalg.qr(torch.stack([uB, uBp], 2).double())  # [N, D, 2]
                Q2 = Q2.transpose(1, 2).float()
            for n_ in range(N):
                q = Q[n_]
                for k in rows_of[n_]:
                    x = delta(k, l)
                    PJ[(k, l)] = (q @ x) @ q
                    if l in BAND:
                        PN[(k, l)] = (QN[n_] @ x) @ QN[n_]
                        P2[(k, l)] = (Q2[n_] @ x) @ Q2[n_]
                        hr, hd = HA[(k, l)].float(), HA[(DONOR[k], l)].float()
                        ai = P25.align_idx(hr.shape[0], hd.shape[0])
                        xa = hd[ai] - hr
                        PA[(k, l)] = (xa @ q.T) @ q
                        PNA[(k, l)] = (xa @ QN[n_].T) @ QN[n_]
            del Q
            if l in BAND:
                del QN
        kr = kept_rows()
        SH.update({l: pooled(PJ, l, kr) for l in WSB})
        result["energy"]["S"] = {str(l): SH[l] for l in WSB}
        result["energy"]["S-noA"] = {str(l): pooled(PN, l, kr) for l in BAND}
        result["energy"]["P2"] = {str(l): pooled(P2, l, kr) for l in BAND}
        result["energy"]["S_alltok"] = {str(l): (sum(float(PA[(k, l)].double().pow(2).sum()) for k in kr)
                                                 / max(1e-30, sum(float((HA[(DONOR[k], l)].float()[P25.align_idx(HA[(k, l)].shape[0], HA[(DONOR[k], l)].shape[0])]
                                                                          - HA[(k, l)].float()).double().pow(2).sum()) for k in kr))) for l in BAND}
        result["dims"].update(dims)
        result["S_E"] = {inf["id"]: [[tok.decode([t]) for t in S_E[n_][0]], [tok.decode([t]) for t in S_E[n_][1]]] for n_, inf in enumerate(INFO)}
        result["answer_forms"] = {inf["id"]: [tok.decode([t]) for t in inf["ans"]] for inf in INFO}
        result["seconds"]["S"] = time.time() - t0
        log(f"S (Jtau union of B and B', layers 24-59, {time.time() - t0:.0f}s): union size median 24/32/39/59 "
            f"{[int(np.median(dims['union'][str(l)])) for l in (24, 32, 39, 59)]}; pooled share of ||h'-h||^2 inside S 24/32/39/59 "
            f"{[round(SH[l], 4) for l in (24, 32, 39, 59)]}, inside S-noA 24/32/39 {[round(result['energy']['S-noA'][str(l)], 4) for l in (24, 32, 39)]}, "
            f"inside the plane 24/32/39 {[round(result['energy']['P2'][str(l)], 4) for l in (24, 32, 39)]}; noA dimension removed (median) "
            f"{[int(np.median(dims['noA_removed'][str(l)])) for l in (24, 32, 39)]}")
        save()

    def whole_forms(phrase: str) -> list:
        """surface_whole of a phrase and of its first word (Run 29's)"""
        p = str(phrase or "").strip()
        if not p:
            return []
        return sorted(set(surface_whole(p)) | set(surface_whole(p.split()[0])))

    # ---------------------------------------------------------------- comparators (energy-matched per layer on the interchange deltas)
    EMB = lm.hf.get_input_embeddings().weight

    def unit_rows(fam: str, ids_):
        if fam == "LL":
            return LLOP.ll_atoms(ops, ids_[:, None])[:, 0].float()
        A_ = EMB[ids_].float()
        return A_ / A_.norm(dim=-1, keepdim=True).clamp_min(1e-12)

    def m_setup() -> None:
        t0 = time.time()
        N = len(INFO)
        kr = kept_rows()
        kp_items = sorted({ROWS[k]["item"] for k in kr})
        rows_of = {n_: [k for k in rkeys if ROWS[k]["item"] == n_] for n_ in range(N)}
        X2 = {l: sum(float(delta_all(k, l).double().pow(2).sum()) for k in kr) for l in BAND}  # Run 36: matched on every description token
        SHA = {l: float(result["energy"]["S_alltok"][str(l)]) for l in BAND}
        info = {"k": {}, "share": {}, "matched": {}, "curve": {}}
        for fam in ("LL", "EMB"):
            Vn = min(int(ops.V), int(EMB.shape[0])) if fam == "EMB" else int(ops.V)
            Ub = unit_rows(fam, torch.as_tensor([inf["tB"] for inf in INFO], device=dev))
            Ubp = unit_rows(fam, torch.as_tensor([inf["tBp"] for inf in INFO], device=dev))
            C = torch.full((N, int(ops.V)), float("-inf"), dtype=torch.float32, device=dev)
            for s in range(0, Vn, NB_CHUNK):
                Rw = unit_rows(fam, torch.arange(s, min(s + NB_CHUNK, Vn), device=dev))
                C[:, s : min(s + NB_CHUNK, Vn)] = torch.maximum(Ub @ Rw.T, Ubp @ Rw.T)
                del Rw
            Qs, keptl = [], []
            EC = torch.zeros(len(BAND), k_tok, dtype=torch.float64)
            ks = torch.arange(1, k_tok + 1, device=dev)
            for n_, inf in enumerate(INFO):
                own = []
                for t in result["S_E_ids"][n_][0] + result["S_E_ids"][n_][1]:
                    if t not in own:
                        own.append(t)
                ok = valid.clone()
                ok[Vn:] = False
                nn_ = P26.pick_neighbours(C[n_], C[n_], ok, own, ks=(k_tok - len(own),), tau=float("inf"), cap=0)["nn"]
                lst = (own + nn_)[:k_tok]
                Q, kept = P28B.nested_basis(unit_rows(fam, torch.as_tensor(lst, device=dev)))
                if n_ in kp_items:  # Run 36: the energy curve on every description token (the aligned deltas)
                    krs = [k_ for k_ in rows_of[n_] if k_ in kr]
                    nk = torch.searchsorted(kept, ks)
                    for li, l in enumerate(BAND):
                        X = torch.cat([delta_all(k, l) for k in krs]).double()
                        e = (X @ Q.T).pow(2).sum(0).cumsum(-1)
                        EC[li] += torch.where(nk > 0, e[(nk - 1).clamp_min(0)], torch.zeros((), dtype=e.dtype, device=dev)).cpu()
                        del X, e
                Qs.append(Q.float().cpu())
                keptl.append(kept.cpu())
                del Q
            del C
            curve = {l: (EC[li] / X2[l]).numpy() for li, l in enumerate(BAND)}
            kl = {}
            for l in BAND:
                k_, s_, m_ = P28B.choose_k(curve[l], SHA[l], EM_TOL)
                kl[l] = k_
                info["k"].setdefault(fam, {})[str(l)] = k_
                info["share"].setdefault(fam, {})[str(l)] = s_
                info["matched"].setdefault(fam, {})[str(l)] = m_
            info["curve"][fam] = {str(l): {str(k): round(float(curve[l][k - 1]), 5) for k in (1, 16, 50, 100, 200, 400, 800, 1600, 3200, k_tok) if k <= k_tok}
                                  for l in (24, 32, 39)}
            for n_ in range(N):
                Qg = Qs[n_].to(dev)
                for l in BAND:
                    nk = int(torch.searchsorted(keptl[n_], torch.tensor(kl[l])))
                    q = Qg[:nk]
                    for k in rows_of[n_]:
                        PM[fam][(k, l)] = (q @ delta(k, l)) @ q
                        PMA[fam][(k, l)] = (delta_all(k, l) @ q.T) @ q
                del Qg
            del Qs
        # PCA: leave-one-out principal directions of the other kept items' interchange deltas
        ents = [{INFO[n_]["bridge"], INFO[n_]["bp"]} for n_ in range(N)]
        for l in BAND:
            X = torch.stack([delta(k, l) for k in kr]).double()
            iot = torch.as_tensor([ROWS[k]["item"] for k in kr], device=dev)
            keep = torch.as_tensor([[not (ents[b] & ents[ROWS[k]["item"]]) for k in kr] for b in range(N)], device=dev)
            kf = keep.double()
            M = (kf @ X) / kf.sum(-1, keepdim=True).clamp_min(1)
            G = X @ X.T
            XM = M @ X.T
            MM = (M * M).sum(-1)
            Gc = (G[None] - XM[:, :, None] - XM[:, None, :] + MM[:, None, None]) * (kf[:, :, None] * kf[:, None, :])
            lam, W = torch.linalg.eigh(Gc)
            WT, rk = P28B.loo_dirs(lam, W, keep, k_pca)
            del Gc, lam, W
            Yk = torch.cat([delta_all(k, l) for k in kr]).double()  # Run 36: the curve on every description token (directions fit as Run 33)
            ik = torch.cat([torch.full((HA[(k, l)].shape[0],), ROWS[k]["item"], dtype=torch.long) for k in kr]).to(dev)
            curve = (P28B.pca_coef(X, M, WT, ik, Yk).pow(2).sum(0).cumsum(0) / Yk.pow(2).sum()).cpu().numpy()
            del Yk, ik
            k_, s_, m_ = P28B.choose_k(curve, SHA[l], EM_TOL)
            info["k"].setdefault("PCA", {})[str(l)] = k_
            info["share"].setdefault("PCA", {})[str(l)] = s_
            info["matched"].setdefault("PCA", {})[str(l)] = m_
            info.setdefault("pca_rank", {})[str(l)] = [int(rk.min()), float(rk.double().mean())]
            if l in (24, 32, 39):
                info["curve"].setdefault("PCA", {})[str(l)] = {str(k): round(float(curve[k - 1]), 5) for k in (1, 16, 50, 100, 200, k_pca) if k <= len(curve)}
            Y = torch.stack([delta(k, l) for k in rkeys]).double()
            ity = torch.as_tensor([ROWS[k]["item"] for k in rkeys], device=dev)
            Pp = P28B.pca_proj(X, M, WT, ity, Y, k_).float()
            for j, k in enumerate(rkeys):
                PM["PCA"][(k, l)] = Pp[j]
            ya = [delta_all(k, l) for k in rkeys]
            Ya = torch.cat(ya).double()
            ita = torch.cat([torch.full((y.shape[0],), ROWS[k]["item"], dtype=torch.long) for y, k in zip(ya, rkeys)]).to(dev)
            Pa = P28B.pca_proj(X, M, WT, ita, Ya, k_).float()
            o_ = 0
            for y, k in zip(ya, rkeys):
                PMA["PCA"][(k, l)] = Pa[o_ : o_ + y.shape[0]]
                o_ += y.shape[0]
            del X, M, WT, Y, Pp, Ya, Pa
        result["energy"]["M"] = info
        for fam in ("LL", "EMB", "PCA"):
            result["energy"][f"M-{fam}"] = {str(l): pooled(PM[fam], l, kr) for l in BAND}
            result["energy"][f"M-{fam}-all"] = {str(l): sum(float(PMA[fam][(k, l)].double().pow(2).sum()) for k in kr) / max(1e-30, X2[l]) for l in BAND}
        result["energy"]["S-noA-all"] = {str(l): sum(float(PNA[(k, l)].double().pow(2).sum()) for k in kr) / max(1e-30, X2[l]) for l in BAND}
        result["energy"]["matched_on"] = "every description token (aligned deltas), pooled over the kept pairs' reader prompts"
        result["seconds"]["M"] = time.time() - t0
        log(f"comparators ({time.time() - t0:.0f}s): k per layer 24/32/39 " + "; ".join(f"{f} {[info['k'][f][str(l)] for l in (24, 32, 39)]}" for f in ("LL", "EMB", "PCA"))
            + "; all-token share vs S's 24/32/39 " + "; ".join(f"{f} {[round(result['energy']['M-' + f + '-all'][str(l)], 4) for l in (24, 32, 39)]}" for f in ("LL", "EMB", "PCA"))
            + f" (S {[round(SHA[l], 4) for l in (24, 32, 39)]}); unmatched layers " + str({f: [l for l, v in info['matched'][f].items() if not v] for f in ("LL", "EMB", "PCA")}))
        save()

    def sp_setup() -> None:
        t0 = time.time()
        kr = kept_rows()
        fve = {}
        for l in BAND:
            x = torch.stack([delta(k, l) for k in rkeys])

            def corr(r_, l=l):
                z = ops.proj(r_, l)
                z[:, ~valid] = float("-inf")
                return z

            outs = [P28.grad_pursuit(x[s : s + 512], corr, lambda ids_, l=l: ops.atoms(l, ids_).float(), SP_K) for s in range(0, x.shape[0], 512)]
            r = torch.cat([o[3] for o in outs])
            comp = x - r
            for j, k in enumerate(rkeys):
                PSP[(k, l)] = comp[j]
            del x, r, comp
        result["energy"]["SP"] = {str(l): pooled(PSP, l, kr) for l in BAND}
        result["seconds"]["SP"] = time.time() - t0
        log(f"pursuit (k {SP_K}, {time.time() - t0:.0f}s): share of ||h'-h||^2 in the sparse J component 24/32/39 "
            f"{[round(result['energy']['SP'][str(l)], 4) for l in (24, 32, 39)]}")
        save()

    def targets(arm: str) -> None:
        TG.clear()
        layers = ARM[arm]["layers"]
        for k in rkeys:
            for l in layers:
                if arm in ("J-all", "C-all", "FULL-all"):
                    hr, hd = HA[(k, l)].float(), HA[(DONOR[k], l)].float()
                    ha = hd[P25.align_idx(hr.shape[0], hd.shape[0])]
                    TG[(k, l)] = hr + PA[(k, l)] if arm == "J-all" else ha - PA[(k, l)] if arm == "C-all" else ha
                    continue
                if arm == "J-noA-all":
                    TG[(k, l)] = HA[(k, l)].float() + PNA[(k, l)]
                    continue
                if arm.endswith("-all") and arm.startswith("M-"):
                    TG[(k, l)] = HA[(k, l)].float() + PMA[arm[2:-4]][(k, l)]
                    continue
                h, hp = HL[(k, l)].float(), HL[(DONOR[k], l)].float()
                if arm == "FULL":
                    t_ = hp
                elif arm in ("J", "J-wide"):
                    t_ = h + PJ[(k, l)]
                elif arm in ("C", "C-wide"):
                    t_ = hp - PJ[(k, l)]
                elif arm == "J-noA":
                    t_ = h + PN[(k, l)]
                elif arm == "C-noA":
                    t_ = hp - PN[(k, l)]
                elif arm.startswith("M-"):
                    t_ = h + PM[arm[2:]][(k, l)]
                elif arm == "P2":
                    t_ = h + P2[(k, l)]
                elif arm == "P2c":
                    t_ = hp - P2[(k, l)]
                elif arm == "SP":
                    t_ = h + PSP[(k, l)]
                elif arm == "SPr":
                    t_ = hp - PSP[(k, l)]
                else:
                    raise KeyError(arm)
                TG[(k, l)] = t_[None]

    def run_arm(arm: str) -> None:
        sp = ARM[arm]
        t0 = time.time()
        diag: dict = {}
        if sp["kind"] == "anchor":
            if not PATCHV:
                patch_sources()
            o = run_rows(dkeys, d_builder(P25.parse_d(sp["d"]), diag), gen=FGEN, deadline=t_hard)
            keys = dkeys
        else:
            targets(arm)
            bld = set_builder(sp["layers"], bool(sp.get("alltok")), diag)
            o = run_rows(dkeys, bld, gen=FGEN, deadline=t_hard)
            o.update(run_rows(pckeys, bld, gen=FGEN, deadline=t_hard))
            keys = rkeys
            TG.clear()
        per = {INFO[n_]["id"]: rec_of(o, n_) for n_ in range(len(INFO))}
        result["conds"][arm] = per
        result["diag"][arm] = diag
        stop_check(o, keys, arm)
        kp = result.get("kept") or ids
        fl = {"prod1": float(np.mean([per[i]["prod1|chat"]["code"] == "fBp" for i in kp])),
              "choice1": float(np.mean([0.5 * (-per[i]["choice1|chat"]["z"][0] + per[i]["choice1|chat"]["z"][1]) > 0 for i in kp])),
              "entity": float(np.mean([0.5 * (-per[i]["entity|chat"]["z"][0] + per[i]["entity|chat"]["z"][1]) > 0 for i in kp])),
              "br": float(np.mean([per[i]["br|chat"]["code"] == "Bp" for i in kp]))}
        if all("prodcand1|chat" in per[i] for i in kp):
            fl["prodcand1"] = float(np.mean([c == "fBp" for i in kp for c in per[i]["prodcand1|chat"]["code"]]))
        result["seconds"].setdefault("conds", {})[arm] = time.time() - t0
        dl = {}
        for l in (24, 32, 39, 59):
            v = [x[str(l)] for x in diag.values() if str(l) in x]
            if v:
                dl[l] = round(float(np.mean([x[2] if len(x) > 2 and x[2] is not None else x[0] for x in v])), 4)
        log(f"{arm}: flips on the kept items {({k: round(v, 3) for k, v in fl.items()})}; displacement ||d||/||h|| by layer {dl} ({time.time() - t0:.0f}s)")
        save()

    # ---------------------------------------------------------------- the run
    done = set()
    for st in steps:
        if time.time() - t_start > t_max:
            result["skipped"].append([st, "t_max"])
            continue
        need = {"S": {"clean", "donor"}, "M": {"S"}, "SPsetup": {"clean", "donor"}}.get(st, set())
        if st in ARM and ARM[st]["kind"] == "set":
            need = {"clean", "donor", "S"} | ({"M"} if st.startswith("M-") else set()) | ({"SPsetup"} if st in ("SP", "SPr") else set())
        if st in ARM and ARM[st]["kind"] == "anchor":
            need = {"clean25"}
        if not need <= done:
            result["skipped"].append([st, f"needs {sorted(need - done)}"])
            continue
        try:
            if st == "clean25":
                run_clean25()
            elif st == "clean":
                run_clean()
            elif st == "donor":
                run_donor()
            elif st == "S":
                s_setup()
            elif st == "M":
                m_setup()
            elif st == "SPsetup":
                sp_setup()
            else:
                run_arm(st)
            done.add(st)
        except Exception as e:  # noqa: BLE001
            import traceback

            result.setdefault("errors", {})[st] = traceback.format_exc()[-3000:]
            log(f"{st}: ERROR {type(e).__name__}: {str(e)[:300]}")
            save()
    if result["skipped"]:
        log(f"skipped {len(result['skipped'])}: {result['skipped'][:8]}")
    result["done"] = True
    save()
    log(f"saved {out_path}, wall {result['wall_s'] / 60:.1f} min, usd est {result['usd_est']:.2f}")
    return json.loads(json.dumps(result, default=lambda o: o.item() if hasattr(o, "item") else (o.tolist() if hasattr(o, "tolist") else str(o))))
# <<< _part2


# ======================================================================================================= Modal app (Run 33's image + run30/33/35)
if modal is not None:
    app = modal.App(os.environ.get("LW600_APP36", APP))
    hf_vol = modal.Volume.from_name("jspace-hf-cache", create_if_missing=True)
    res_vol = modal.Volume.from_name("paperA-results", create_if_missing=True)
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
        .add_local_file(str(WS / POOL_REL), PATHS["pool"])
        .add_local_file(str(_HERE.parent / "lesion_formats.py"), f"{CODE}/lesion_formats.py")
        .add_local_file(str(_HERE.parent / "lesion_answers.py"), f"{CODE}/lesion_answers.py")
        .add_local_file(str(_HERE.parent / "lesion_anomia.py"), f"{CODE}/lesion_anomia.py")
        .add_local_file(str(_HERE.parent / "run9c_lesion.py"), f"{CODE}/run9c_lesion.py")
        .add_local_file(str(_HERE.parent / "run9d_lesion.py"), f"{CODE}/run9d_lesion.py")
        .add_local_file(str(_HERE.parent / "run16_mhanomia.py"), f"{CODE}/run16_mhanomia.py")
        .add_local_file(str(_HERE.parent / "run19_ll_operator.py"), f"{CODE}/run19_ll_operator.py")
        .add_local_file(str(_HERE.parent / "run20_chatmu.py"), f"{CODE}/run20_chatmu.py")
        .add_local_file(str(_HERE.parent / "run22_swap.py"), f"{CODE}/run22_swap.py")
        .add_local_file(str(_HERE.parent / "run24_probe.py"), f"{CODE}/run24_probe.py")
        .add_local_file(str(_HERE.parent / "run25_probe.py"), f"{CODE}/run25_probe.py")
        .add_local_file(str(_HERE.parent / "run26_probe.py"), f"{CODE}/run26_probe.py")
        .add_local_file(str(_HERE.parent / "run26b_probe.py"), f"{CODE}/run26b_probe.py")
        .add_local_file(str(_HERE.parent / "run27_probe.py"), f"{CODE}/run27_probe.py")
        .add_local_file(str(_HERE.parent / "run28_probe.py"), f"{CODE}/run28_probe.py")
        .add_local_file(str(_HERE.parent / "run28b_probe.py"), f"{CODE}/run28b_probe.py")
        .add_local_file(str(_HERE.parent / "run29_probe.py"), f"{CODE}/run29_probe.py")
        .add_local_file(str(_HERE.parent / "run30_probe.py"), f"{CODE}/run30_probe.py")
        .add_local_file(str(_HERE.parent / "run33_probe.py"), f"{CODE}/run33_probe.py")
        .add_local_file(str(_HERE.parent / "run35_probe.py"), f"{CODE}/run35_probe.py")
        .add_local_file(str(WS / ITEMS_F_REL), PATHS["items_f"])
    )
    SECRETS = [modal.Secret.from_name("huggingface-secret")]

    @app.function(image=_img, gpu="H100", volumes={"/cache": hf_vol, "/results": res_vol}, secrets=SECRETS,
                  timeout=MODAL_TIMEOUT_S, startup_timeout=STARTUP_TIMEOUT_S, memory=98304, cpu=8, scaledown_window=2)
    def run36(model_key: str, stage: str, cfg_json: str = "{}") -> dict:
        """Run 36: stage p1 = Part 1 (Run 35's _run35 on the held-out items), stage p2 = Part 2 (_part2, Run 33's every-token interchange)"""
        cfg = json.loads(cfg_json or "{}")
        if stage.startswith("p1"):
            return _part1(model_key, cfg, hf_vol, res_vol)
        return _part2(model_key, stage, {"ids": HELD_OUT, "steps": P2_STEPS, **cfg}, hf_vol, res_vol)
