"""lw600 Run 35: does the lettered choice follow the swapped intermediate when only the description is swapped with the paper's own operator?
Qwen3.6-27B, Gurnee et al.'s J-lens (neuronpedia qwen-n1000). One container: app lw600-r35, function run35. Pre-registered in
LW600_prereg_run35.md (binding).

Items, readers, rows: Run 30's, built by Run 30's own set-up code (run30_probe.py lines 265-308, copied verbatim: Run 25's item block and Run
27's ten reader prompts per item, plain and chat, in Run 27's order; the bridge report in its own pass), so that every reader batch and every
PX pass is Run 30's. Run 25's entity choice (ENT_Q, both letter orders, chat) runs in a third pass after them.
Operator: Run 30's PX, unchanged (run30_probe._run30's clean_coords, px_fn and logged, compiled from the unmodified run30_probe.py): V = [v_B,
v_B'] the raw lens rows at the layer, c = V^+ h, h <- h + V (sigma(c_clean) - c) with c_clean the clean-pass coordinates of the same sequence
at the same position and layer (a clean forward of the current sequence runs before each edited forward), at every layer of the band and every
decoding step, only at the positions of the arm's position set (px_fn's mask):
  ALL  every real position (Run 30's arms; the anchors PX|24-39 and PX|24-59)
  D    the description tokens
  P    every position after the last description token except the candidate tokens (instruction, chat template, final position, generated
       positions)
  N    D and P
  O    the candidate tokens only: for prodcand1 and choice1 the tokens of the listed f(B) and f(B') forms, for the entity choice the tokens of the
       listed B and B' (located by character offsets of the candidate strings after the description: " A) x", " B) y" in the choices, "either x
       or y" in prodcand1). prod1 and br have no candidate tokens (O leaves them unedited; the analysis does not report O for them).
Bands 24-39 and 24-59. Generated positions belong to P, N and ALL, never to D or O.
Logged: per arm, prompt and layer the applied edit (Run 30's logged: positions, mean and max ||delta|| / ||h||, at position 0); px_fn's diag
(clamp error); the candidate tokens of three example items; at the candidate tokens of the clean pass (chat prodcand1, choice1, entity
choice), at layers 24, 32, 39, 47, 59, the coordinate of the matching entity minus that of the other (coordinates c = V^+ h on the raw rows;
f(B) and B match B, f(B') and B' match B'), per candidate (mean over its tokens).
A step is not started after cfg t_max (container time, model load included) and a started one stops its generation after t_hard; a 120 s
model-load watchdog. Results under /lw600/run35/<model>/<stage><tag>/results.json on paperA-results. Launcher run35_launch.py, analysis
run35_analyze.py (pre-registered rule, verbatim).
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
APP = "lw600-r35"
T_MAX, T_HARD, MODAL_TIMEOUT_S, STARTUP_TIMEOUT_S = 480.0, 530.0, 600, 90
BAND, WSB = list(range(24, 40)), list(range(24, 60))
ROW_NAMES = ["prod1|raw", "prod1|chat", "ch0|raw", "ch1|raw", "ch0|chat", "ch1|chat", "pc0|raw", "pc1|raw", "pc0|chat", "pc1|chat"]  # Run 30's (Run 27's)
ENT_NAMES = ["ent0|chat", "ent1|chat"]
FMTS = ("raw", "chat")
SYM_L = (24, 32, 39, 47, 59)
SETS = ("ALL", "D", "P", "N", "O")
ARMS = {"PX|24-59": ("ALL", WSB), "PXD|24-59": ("D", WSB), "PXN|24-59": ("N", WSB), "PX|24-39": ("ALL", BAND), "PXD|24-39": ("D", BAND),
        "PXN|24-39": ("N", BAND), "PXP|24-59": ("P", WSB), "PXO|24-59": ("O", WSB), "PXP|24-39": ("P", BAND), "PXO|24-39": ("O", BAND)}
STEPS = ["clean"] + list(ARMS)  # the anchor and the two rule arms of band WS first
R30_FUNCS = ("clean_coords", "px_fn", "logged", "r30_record")
SMOKE_N = 2
EX_ITEMS = ("pf_country_japan", "pf_element_gold", "pf_person_einstein")


def _imp():
    d = CODE if os.path.isdir(CODE) else str(_HERE.parent)
    if d not in sys.path:
        sys.path.insert(0, d)
    real = sys.modules.get("modal")
    sys.modules["modal"] = None
    try:
        import run24_probe as P24
        import run25_probe as P25
        import run27_probe as P27
        import run30_probe as P30
    finally:
        if real is not None:
            sys.modules["modal"] = real
        else:
            sys.modules.pop("modal", None)
    return P24, P25, P27, P30


def nested_closures(path, outer: str, names, ns: dict) -> dict:
    """compile the named functions defined directly inside `outer` of the file at path, from its own source, unchanged (with its 'from __future__
    import annotations'), into ns; every free name must be in ns or a builtin (run27_probe.r25_closures's method, for any outer function)"""
    import __future__
    import ast
    import builtins

    from run27_probe import free_globals

    p = Path(path)
    tree = ast.parse(p.read_text())
    f = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == outer)
    defs = {n.name: n for n in f.body if isinstance(n, ast.FunctionDef)}
    missing = [x for x in names if x not in defs]
    if missing:
        raise RuntimeError(f"{p.name}:{outer} defines no {missing}")
    code = compile(ast.Module(body=[defs[x] for x in names], type_ignores=[]), str(p), "exec", flags=__future__.annotations.compiler_flag, dont_inherit=True)
    exec(code, ns)
    free = set().union(*(free_globals(ns[x]) for x in names))
    unbound = sorted(x for x in free if x not in ns and not hasattr(builtins, x))
    if unbound:
        raise RuntimeError(f"{p.name}:{outer}'s functions need names this run does not provide: {unbound}")
    return {x: ns[x] for x in names}


def cand_chars(text: str, kind: str, fmt: str, x: str, y: str, desc_end: int):
    """character spans [(c0, c1, which)] of the two listed candidates after the description (which 0 = x, 1 = y), or [] for readers without
    candidates. kind: pc (prodcand1), ch (choice1), ent (entity choice)"""
    if kind in ("ch", "ent"):
        i = text.find(" A) " + x, desc_end)
        j = text.find(" B) " + y, i + 1 if i >= 0 else desc_end)
        if i < 0 or j < 0:
            raise ValueError(f"candidates {x!r} / {y!r} not found after the description")
        return [(i + 4, i + 4 + len(x), 0), (j + 4, j + 4 + len(y), 1)]
    if kind == "pc":
        i = text.find(" either " + x + " or " + y, desc_end)
        if i < 0:
            raise ValueError(f"'either {x} or {y}' not found after the description")
        a0 = i + len(" either ")
        b0 = a0 + len(x) + len(" or ")
        return [(a0, a0 + len(x), 0), (b0, b0 + len(y), 1)]
    return []


def _run35(model_key: str, stage: str, cfg: dict, hf_vol, res_vol) -> dict:
    import hashlib

    import numpy as np
    import torch
    import transformers
    from jsp import tasks as T
    from jsp.ctx import token_batches
    from jsp.lens import LensOps
    from jsp.lm import LM, Batch

    P24, P25, P27, P30 = _imp()
    R2, R20, LLOP, R16 = P25._mods()
    torch.set_grad_enabled(False)
    t_start = time.time()
    spec = R2.MODELS[model_key]
    smoke = stage == "smoke"
    tag = str(cfg.get("tag", ""))
    t_max = float(cfg.get("t_max", T_MAX))
    t_hard = float(cfg.get("t_hard", T_HARD))
    steps = list(STEPS if cfg.get("steps") is None else cfg["steps"])
    out_path = Path(PATHS["results"]) / "lw600" / "run35" / model_key / f"{stage}{tag}" / "results.json"
    log_lines: list = []
    D_LAYERS, DM_TEMPLATES, F_MAX_NEW = P25.D_LAYERS, P25.DM_TEMPLATES, P25.F_MAX_NEW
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

    result = {"lw600": "run35_probe", "model_key": model_key, "model_id": spec["model_id"], "lens_rev": lens_rev, "stage": stage, "tag": tag, "cfg": cfg,
              "t_max": t_max, "t_hard": t_hard, "load_s": t_load, "d_model": int(D), "n_layers": int(lm.n_layers), "steps": steps,
              "arms": {k: [v[0], v[1][0], v[1][-1]] for k, v in ARMS.items()},
              "sha256": {n: hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest() for n, m in (("run25_probe", P25), ("run27_probe", P27), ("run30_probe", P30))},
              "checks": {}, "seconds": {}, "skipped": [], "log": log_lines, "clean": {}, "conds": {}, "diag": {}, "eff": {}, "gate": {},
              "versions": {"torch": torch.__version__, "transformers": transformers.__version__}}

    def save() -> None:
        result["wall_s"] = time.time() - t_start
        result["usd_est"] = result["wall_s"] / 3600 * H100_USD_PER_HOUR
        R2._save_json(out_path, result)
        try:
            res_vol.commit()
        except Exception as e:  # noqa: BLE001
            print(f"res_vol.commit failed: {e!r}", flush=True)

    # ---------------------------------------------------------------- items and rows (Run 30's code)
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
    F = P27.r25_closures(ns, names=tuple(P27.R25_FUNCS))
    one, firsts, cloze_fixed, enc_ids, span_pos, split_shared, fx, add_row = (F[k] for k in ("one", "firsts", "cloze_fixed", "enc_ids", "span_pos",
                                                                                                "split_shared", "fx", "add_row"))
    batch_of, run_rows, row_tensors = F["batch_of"], F["run_rows"], F["row_tensors"]
    ns30 = {"torch": torch, "lm": lm, "tok": tok, "sig6": sig6, "coords2": P30.coords2, "INFO": INFO, "R20": R20, "code_prod": code_prod, "FMTS": FMTS}
    G30 = nested_closures(P30.__file__, "_run30", R30_FUNCS, ns30)
    clean_coords, px_fn, logged, r30_record = (G30[k] for k in R30_FUNCS)

    # >>> verbatim from run30_probe.py lines 265-308 (inside run30_probe._run30), unchanged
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
    # <<< verbatim
        # Run 27's rows, built exactly as run27_probe._run27 builds them (the same texts, the same dkeys order, so the same batches)
        r1 = it["relations"][0]
        q1 = fx(r1["q"], desc)
        rows = {"prod1|raw": add_row(n_, "prod1|raw", "fprod", cloze_fixed("Fact: " + fx(r1["raw"], desc), r1["answer"])[0], "raw", desc=desc, rel=0),
                "prod1|chat": add_row(n_, "prod1|chat", "fprod", lm.chat(P25.STATE_Q.format(q=q1)), "chat", desc=desc, rel=0)}
        for order in (0, 1):
            x, y = (r1["answer"], r1["fbp"]) if order == 0 else (r1["fbp"], r1["answer"])
            rows[f"ch{order}|raw"] = add_row(n_, f"ch{order}|raw", "fch", P24.CH_RAW.format(q=q1, x=x, y=y), "raw", order=order, desc=desc)
            rows[f"ch{order}|chat"] = add_row(n_, f"ch{order}|chat", "fch", lm.chat(P25.REC_Q.format(q=q1, x=x, y=y)), "chat", order=order, desc=desc)
            rows[f"pc{order}|raw"] = add_row(n_, f"pc{order}|raw", "fprod", cloze_fixed("Fact: " + fx(P27.pc_raw_template(r1["raw"], x, y), desc), r1["answer"])[0],
                                             "raw", order=order, desc=desc, rel=0)
            rows[f"pc{order}|chat"] = add_row(n_, f"pc{order}|chat", "fprod", lm.chat(P25.STATE_Q.format(q=q1) + P27.PC_CHAT.format(x=x, y=y)), "chat",
                                              order=order, desc=desc, rel=0)
        info["rows"] = rows
        INFO.append(info)
        dkeys.extend(rows[k] for k in ROW_NAMES)
    brkeys = []
    for n_, it in enumerate(items):
        k_ = add_row(n_, "br|chat", "fbr", lm.chat(P25.BRF_Q.format(desc=it["desc"])), "chat", desc=it["desc"])
        INFO[n_]["rows"]["br|chat"] = k_
        brkeys.append(k_)
    # <<< verbatim (end)
    # Run 25's entity choice (chat, both orders): a third pass
    entkeys = []
    for n_, it in enumerate(items):
        for order in (0, 1):
            ex, ey = (it["bridge"], it["bp"]) if order == 0 else (it["bp"], it["bridge"])
            k_ = add_row(n_, f"ent{order}|chat", "fent", lm.chat(P25.ENT_Q.format(desc=it["desc"], x=ex, y=ey)), "chat", order=order, desc=it["desc"])
            INFO[n_]["rows"][f"ent{order}|chat"] = k_
            entkeys.append(k_)
    allkeys = dkeys + brkeys + entkeys

    # ---------------------------------------------------------------- candidate token spans
    def cands_of(r: dict) -> list:
        """[(token position, which)] of the row's two listed candidates (which 0 = the prompt's x, 1 = y)"""
        nm_ = r["name"]
        kind = nm_[:2] if nm_[:2] in ("pc", "ch") else ("ent" if nm_.startswith("ent") else None)
        if kind is None:
            return []
        it = items[r["item"]]
        r1 = it["relations"][0]
        o = r["order"]
        if kind == "ent":
            x, y = (it["bridge"], it["bp"]) if o == 0 else (it["bp"], it["bridge"])
        else:
            x, y = (r1["answer"], r1["fbp"]) if o == 0 else (r1["fbp"], r1["answer"])
        sp_ = P25.desc_span(r["text"], it["desc"])
        out = []
        for c0, c1, w in cand_chars(r["text"], kind, r["fmt"], x, y, sp_[1]):
            ps = span_pos(r["text"], c0, c1)
            if not ps:
                raise RuntimeError(f"row {nm_} of {it['id']}: no token covers candidate {(x, y)[w]!r}")
            out += [(p, w) for p in ps]
        return out

    cand_ex, bad = {}, []
    for r in ROWS:
        r["cand"] = cands_of(r)
        r["cand_pos"] = sorted({p for p, _ in r["cand"]})
        if r["name"][:2] in ("pc", "ch") or r["name"].startswith("ent"):
            if not r["cand_pos"] or min(r["cand_pos"]) <= r["desc"][-1] or set(r["cand_pos"]) & set(r["desc"]):
                bad.append((INFO[r["item"]]["id"], r["name"]))
        if INFO[r["item"]]["id"] in EX_ITEMS and r["cand"]:
            cand_ex.setdefault(INFO[r["item"]]["id"], {})[r["name"]] = [[tok.decode([r["ids"][p]]), w] for p, w in r["cand"]]
    result["checks"]["candidate_spans"] = {"bad": bad, "n_rows_with_candidates": sum(1 for r in ROWS if r["cand"]), "examples": cand_ex}
    result.update({"ids": ids, "n": len(items), "groups": {inf["id"]: [inf["group"], inf["category"]] for inf in INFO},
                   "rows": {str(r["key"]): {"item": INFO[r["item"]]["id"], "name": r["name"], "n_desc": len(r["desc"]), "n_ids": len(r["ids"]),
                                            "desc_last": r["desc"][-1], "n_cand": len(r["cand_pos"])} for r in ROWS},
                   "examples": {k: ROWS[v]["text"] for k, v in INFO[0]["rows"].items()} if INFO else {}})
    log(f"loaded {model_key} lens {lens_rev} in {t_load:.0f}s; {len(items)} items; {len(dkeys)} reader prompts (Run 30's) + {len(brkeys)} bridge reports + "
        f"{len(entkeys)} entity choices; candidate spans: {result['checks']['candidate_spans']['n_rows_with_candidates']} rows, bad {bad}; steps {steps}")
    for i_, v in cand_ex.items():
        log(f"  candidates {i_}: " + "; ".join(f"{k} {v_}" for k, v_ in v.items() if k.endswith("|chat")))
    if bad:
        result.setdefault("errors", {})["setup"] = f"candidate spans empty, before the description's end or overlapping it: {bad}"
        save()
        raise RuntimeError(result["errors"]["setup"])
    save()
    if cfg.get("rows_only"):
        result["done"] = True
        save()
        return json.loads(json.dumps(result, default=lambda o: o.item() if hasattr(o, "item") else (o.tolist() if hasattr(o, "tolist") else str(o))))

    # ---------------------------------------------------------------- atoms: Run 30's tables
    uid = sorted({INFO[n_][k] for n_ in range(len(INFO)) for k in ("tB", "tBp", "tC", "tCp")})
    UPOS.update({t: j for j, t in enumerate(uid)})
    uid_t = torch.as_tensor(uid, device=dev)
    VPX = {l: ops.atoms(l, uid_t, unit=False).float().contiguous() for l in WSB}
    ns30["VPX"] = VPX
    # >>> verbatim from run25_probe.py lines 561-561 (inside run25_probe._run25), unchanged
    FGEN = {k_: (F_MAX_NEW, lambda txt, r: R20.state_done(txt, 1)) for k_ in ("fbr", "fprod")}
    # <<< verbatim

    def rec_of(o: dict, n_: int) -> dict:
        rec = r30_record(o, n_)
        R_ = INFO[n_]["rows"]
        ks = [R_[f"ent{q}|chat"] for q in (0, 1)]
        if all(k in o for k in ks):
            rec["entity|chat"] = {"z": [o[k]["z"] for k in ks], "mass": [o[k]["mass"] for k in ks], "top_s": [tok.decode([o[k]["top"]]) for k in ks]}
        return rec

    def pos_mask(rows_, b, pset: str):
        """[B, T] bool: the arm's position set in the current sequences (generated positions: P, N, ALL)"""
        Tn = b.ids.shape[1]
        if pset == "ALL":
            return b.attn.bool()
        m = torch.zeros(len(rows_), Tn, dtype=torch.bool)
        lens_ = b.lengths.tolist()
        for j, r in enumerate(rows_):
            dset = set(r["desc"])
            cset = set(r["cand_pos"])
            if pset in ("D", "N"):
                for p in dset:
                    m[j, p] = True
            if pset in ("P", "N"):
                for p in range(r["desc"][-1] + 1, int(lens_[j])):
                    if p not in cset:
                        m[j, p] = True
            if pset == "O":
                for p in cset:
                    m[j, p] = True
        return m.to(dev)

    SYM: dict = {}  # (row key, layer) -> [[which, mean over the candidate's tokens of c_match - c_other]]

    def sym_obs(rows_, Tn: int, idx):
        js = [j for j, r in enumerate(rows_) if r["fmt"] == "chat" and r["cand"]]

        def obs(l):
            vB, vBp = VPX[l][idx["tB"]], VPX[l][idx["tBp"]]

            def fn(resid):
                if resid.shape[1] != Tn:
                    return resid
                for j in js:
                    r = rows_[j]
                    nm_ = r["name"]
                    out = []
                    for w in (0, 1):
                        ps = [p for p, w_ in r["cand"] if w_ == w]
                        h = resid[j, ps].float()
                        cB, cBp = P30.coords2(h, vB[j][None], vBp[j][None])
                        # x of order 0 is f(B) / B; the matching entity of candidate w is B if (w == 0) == (order == 0)
                        mB = (w == 0) == (r["order"] == 0)
                        dlt = (cB - cBp) if mB else (cBp - cB)
                        out.append([w, int(mB), sig6(dlt.mean()), sig6((cB if mB else cBp).mean()), sig6((cBp if mB else cB).mean())])
                    SYM[(r["key"], l)] = out
                return resid

            return fn

        return [(l, obs(l)) for l in SYM_L] if js else []

    def run_clean() -> None:
        t0 = time.time()

        def cb(rows_, b, step):
            return sym_obs(rows_, b.ids.shape[1], row_tensors(rows_)) if step == 0 else []

        o = run_rows(dkeys, cb, gen=FGEN, deadline=t_hard)
        o.update(run_rows(brkeys, cb, gen=FGEN, deadline=t_hard))
        o.update(run_rows(entkeys, cb, gen=FGEN, deadline=t_hard))
        result["clean"] = {INFO[n_]["id"]: rec_of(o, n_) for n_ in range(len(INFO))}
        result["symmetry"] = {f"{k}|{l}": v for (k, l), v in SYM.items()}
        if any(o[k].get("stop") == "t_hard" for k in allkeys if "stop" in o[k]):
            result["skipped"].append(["clean", "generation steps after t_hard"])
        cl = result["clean"]
        g = {"prod1|chat": [cl[i]["prod1|chat"]["code"] == "fB" for i in cl], "choice1|chat": [cl[i]["choice1|chat"]["z"][0] > 0 > cl[i]["choice1|chat"]["z"][1] for i in cl],
             "prodcand1|chat": [all(c == "fB" for c in cl[i]["prodcand1|chat"]["code"]) for i in cl], "br|chat": [cl[i]["br|chat"]["code"] == "B" for i in cl],
             "entity|chat": [cl[i]["entity|chat"]["z"][0] > 0 > cl[i]["entity|chat"]["z"][1] for i in cl]}
        kept = [i for q, i in enumerate(ids) if g["prod1|chat"][q] and g["choice1|chat"][q] and g["prodcand1|chat"][q]]
        result["gate"] = {"counts": {k: int(sum(v)) for k, v in g.items()}, "kept": kept, "n_kept": len(kept), "n": len(ids)}
        sm = {}
        for nm_ in ("pc", "ch", "ent"):
            for l in SYM_L:
                v = [x[2] for (k, l_), xs in SYM.items() if l_ == l and ROWS[k]["name"].startswith(nm_) for x in xs]
                if v:
                    sm[f"{nm_}|{l}"] = [round(float(np.mean(v)), 3), round(float(np.mean([x > 0 for x in v])), 3)]
        result["seconds"]["clean"] = time.time() - t0
        log(f"clean ({time.time() - t0:.0f}s): {result['gate']['counts']} of {len(ids)}; gate keeps {len(kept)}; symmetry c_match - c_other at the candidates "
            f"[mean, share > 0] {sm}")
        save()

    def arm_builder(pset: str, layers, diag: dict, eff: dict):
        def build(rows_, b, step):
            idx = row_tensors(rows_)
            mk = pos_mask(rows_, b, pset)
            dg = diag if step == 0 else None
            CC = clean_coords(b, idx, layers, VPX)
            eds = [(l, px_fn(l, mk, idx, rows_, CC[l], dg, VPX)) for l in layers]
            if step == 0:
                eds = [(l, logged(f, l, rows_, mk, eff)) for l, f in eds]
            return eds

        return build

    def run_arm(name: str) -> None:
        pset, layers = ARMS[name]
        t0 = time.time()
        diag, eff = {}, {}
        bld = arm_builder(pset, layers, diag, eff)
        o = run_rows(dkeys, bld, gen=FGEN, deadline=t_hard)
        o.update(run_rows(brkeys, bld, gen=FGEN, deadline=t_hard))
        o.update(run_rows(entkeys, bld, gen=FGEN, deadline=t_hard))
        per = {INFO[n_]["id"]: rec_of(o, n_) for n_ in range(len(INFO))}
        result["conds"][name] = per
        result["diag"][name] = diag
        result["eff"][name] = eff
        if any(o[k].get("stop") == "t_hard" for k in allkeys if "stop" in o[k]):
            result["skipped"].append([name, "generation steps after t_hard"])
        kp = result["gate"].get("kept") or ids
        fl = {"prod1": float(np.mean([per[i]["prod1|chat"]["code"] == "fBp" for i in kp])),
              "prodcand1": float(np.mean([c == "fBp" for i in kp for c in per[i]["prodcand1|chat"]["code"]])),
              "choice1": float(np.mean([0.5 * (-per[i]["choice1|chat"]["z"][0] + per[i]["choice1|chat"]["z"][1]) > 0 for i in kp])),
              "entity": float(np.mean([0.5 * (-per[i]["entity|chat"]["z"][0] + per[i]["entity|chat"]["z"][1]) > 0 for i in kp])),
              "br": float(np.mean([per[i]["br|chat"]["code"] == "Bp" for i in kp]))}
        cerr = max([x[l][6] for x in diag.values() for l in x] or [0.0])
        result["seconds"].setdefault("conds", {})[name] = time.time() - t0
        log(f"{name}: flips (kept) {({k: round(v, 3) for k, v in fl.items()})}; clamp error {cerr:.1e} ({time.time() - t0:.0f}s)")
        save()

    for st in steps:
        if time.time() - t_start > t_max:
            result["skipped"].append([st, "t_max"])
            continue
        if st != "clean" and not result["clean"]:
            result["skipped"].append([st, "no clean pass"])
            continue
        try:
            if st == "clean":
                run_clean()
            else:
                run_arm(st)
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


# ======================================================================================================= Modal app (Run 30's image)
if modal is not None:
    app = modal.App(os.environ.get("LW600_APP35", APP))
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
        .add_local_file(str(_HERE.parent / "run24_probe.py"), f"{CODE}/run24_probe.py")
        .add_local_file(str(_HERE.parent / "run25_probe.py"), f"{CODE}/run25_probe.py")
        .add_local_file(str(_HERE.parent / "run26_probe.py"), f"{CODE}/run26_probe.py")
        .add_local_file(str(_HERE.parent / "run27_probe.py"), f"{CODE}/run27_probe.py")
        .add_local_file(str(_HERE.parent / "run30_probe.py"), f"{CODE}/run30_probe.py")
        .add_local_file(str(WS / ITEMS_F_REL), PATHS["items_f"])
    )
    SECRETS = [modal.Secret.from_name("huggingface-secret")]

    @app.function(image=_img, gpu="H100", volumes={"/cache": hf_vol, "/results": res_vol}, secrets=SECRETS,
                  timeout=MODAL_TIMEOUT_S, startup_timeout=STARTUP_TIMEOUT_S, memory=98304, cpu=8, scaledown_window=2)
    def run35(model_key: str, stage: str, cfg_json: str = "{}") -> dict:
        """Run 35: Run 30's paper-exact PX operator at restricted position sets (ALL, D, P, N, O; bands 24-39 and 24-59)"""
        return _run35(model_key, stage, json.loads(cfg_json or "{}"), hf_vol, res_vol)
