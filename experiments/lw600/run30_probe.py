"""lw600 Run 30: after a J swap of the middle entity, does the model still hold the original, and does Gurnee et al.'s all-position swap reach
readers other than the top-1 next token? Qwen3.6-27B, Gurnee et al.'s J-lens (neuronpedia qwen-n1000). One container: app lw600-r30,
function run30. Pre-registered in LW600_prereg_run30.md (with LW600_prereg_run30_erratum.md); that file is binding.

Items: Run 24 Part F's 34 items (run25_probe.E_IDS, data/run24_items_v1.json), relation 1. The pre-registered readers are the chat ones. Run
27's ten reader prompts per item (plain and chat) are run exactly as Run 27 built and ordered them, so that every reader batch is Run 27's
(bf16 results depend on the batch: the GPU smoke call showed clean log-odds differences up to 0.2 when the batch differed); the plain readers
are reported as secondary (Run 27: the plain choice is unusable). The bridge report runs in its own pass after them.
Readers (Run 27's, chat): prod1 (free generation of the answer word, STATE_Q), prodcand1 (the same with " It is either x or y." appended, both
orders), choice1 (lettered A/B choice, REC_Q, both orders, step 0), plus the bridge report br (Run 24/25's "Name <description>. Reply with
the name only.", generated, coded B / B'). Step-0 scores toward the swapped-in entity: prod1 and br lo (log-sum-exp over first tokens),
prodcand1 the order mean of lo, choice1 0.5 (-z0 + z1). Generation: greedy, up to 12 new tokens, Run 20's state_done; every decoding step re-runs
the whole sequence with the same edits (Run 24/25's run_rows).

Part A conditions (every decoding step; "every position" = every real token of the current sequence, the chat template and generated tokens
included):
  clean      no edit (observers only)
  D          Run 27's D|J|x1 exactly: Run 25 Part D's closed-loop one-sided J swap h <- h + a (u_B' - u_B), a = <h, u_B> recomputed from
             the edited stream at every layer and token (u_B, u_B' the unit J atoms of the leading-space tokens of B and B'), at the
             description tokens, layers 24-39. Run 25's own functions (swap_fn, d_builder, run_rows, ...) compiled from run25_probe.py,
             unchanged, through run27_probe.r25_closures. The anchor: must reproduce Run 27's chat D|J|x1.
  ALL        the same operator (Run 25's swap_fn, kind J) at every position, layers 24-39; its a is recorded per prompt, layer and position at
             step 0 (the equal-norm schedule of the two controls)
  ALL-wide   the same at every position, layers 24-47
  LL@ALL     logit-lens exchange at equal norm: d = s x / ||x||, x = LL(B') - LL(B) (unit unembedding rows times the final-norm gain, Run
             25's LLA), s = a_ALL ||u_B' - u_B|| (run25_probe.equal_dose) with a_ALL the ALL arm's recorded a at the same prompt, layer and
             position, at every position, layers 24-39. Generated positions (decoding steps after 0) have no recorded a: there s uses the
             control stream's own a = <h, u_B> (logged as n_own).
  NB@ALL     the same with x = u_C' - u_C, the J atoms of the item's unrelated same-category pair (nb_c, nb_cp; Run 25's NB)
  Secondary, labelled, not in the pre-registered rule (paper-exact operator, Gurnee et al. section 2.5 / 3.3):
  PX|24-39, PX|24-59, PX|24-47 (in that order), and PXu|24-39
             lens-coordinate patch with the two J-lens vectors V = [v_B, v_B'] (rows of W_U J_l as the lens defines them, NOT unit
             normalised), c = V^+ h, h <- h + V (sigma(c_clean) - c): both coordinates exchanged and clamped at every layer of the band to the
             swapped clean-pass coordinates of the same sequence at the same position (a clean forward of the current sequence runs before
             each edited forward), every position, layers 24-39, 24-59 (the paper's workspace band, about 38-92 percent of depth) and 24-47.
             PXu|24-39: the same with unit-normalised J atoms (u_B, u_B') in place of the raw rows (the convention of jsp interv.lens_swap).
             At the first band layer this is exactly the paper's h + V(sigma(c) - c); the orthogonal complement of span{v_B, v_B'} is not
             touched at any layer.
Per condition, prompt and layer (step 0): the operator's own diag (Run 25's six numbers: mean a/||h||, mean |a|, mean ||d||/||h||, mean ||d||,
mean ||h||, share a > 0; n_own for the controls) and the applied edit (out - in at the edited positions, bf16 as applied): number of positions
edited, mean and max ||delta||/||h||, ||delta||/||h|| at position 0, mean ||delta||.

Part B (reported, no move). Directions, per item, layer 16-63 and position class (pos 0 = the last token of the entity / description, pos 1 =
the final token): d = mean h(B') - mean h(B) over 10 held-out chat contexts that name the entity (Run 24's 8 neutral templates as the user turn,
and STATE_Q of relations 2 and 3 with the entity named; relation 1, the test prompt, is held out). Split: d_J2 = the orthogonal projection of d
on span{u_B, u_B'} (unit J atoms at that layer) and d - d_J2; d_Jt = the projection on the span of the union of B's and B''s 200-direction J
neighbourhoods (Run 26's Jtau: the entity's whole-word single-token forms S_E, then every valid token whose unit atom has cosine >= 0.43376
with an atom of S_E, highest first, at most 200 in all; the other entity's whole-word forms left out) and d - d_Jt. Layer 63 has no Jacobian
in the lens (layers 0-62): there J_63 = I (the final layer's lens is the identity; its vectors are the gain-scaled unembedding rows). Captured
(step 0, the prod1|chat prompt, both positions, layers 16-63) under clean, every condition, and two references: the prod1|chat prompt with B'
named in place of the description (B' = -1) and with B named (reported). The projections <h, d_part> are saved; run30_analyze.py calibrates
them per part (clean described-B prompt +1, B'-named prompt -1) and applies the pre-registered reading.
Order: clean, D, ALL, ALL-wide, LL@ALL, NB@ALL, Part B (references, directions, neighbourhoods, projections), PX|24-39, PX|24-59, PX|24-47, PXu|24-39.
A step is not started after cfg t_max (container time, model load included) and a started one stops its generation after t_hard; a 120 s
model-load watchdog (cfg load_kill) ends the container. Results under /lw600/run30/<model>/<stage><tag>/results.json on the volume
paperA-results, saved after every step. Launcher: run30_launch.py. Analysis: run30_analyze.py (pre-registered rule, verbatim).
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
APP = "lw600-r30"
T_MAX, T_HARD, MODAL_TIMEOUT_S, STARTUP_TIMEOUT_S = 330.0, 380.0, 480, 90
BAND, WIDE, WSB = list(range(24, 40)), list(range(24, 48)), list(range(24, 60))
PB_LAYERS = list(range(16, 64))
ROW_NAMES = ["prod1|raw", "prod1|chat", "ch0|raw", "ch1|raw", "ch0|chat", "ch1|chat", "pc0|raw", "pc1|raw", "pc0|chat", "pc1|chat"]  # Run 27's rows, in its order
BR_NAMES = ["br|chat"]  # the bridge report: a separate pass, so that the reader batches are exactly Run 27's
FMTS = ("raw", "chat")
REF_NAMES = {"prod1|chat|Bp": "ref_Bp", "prod1|chat|B": "ref_B"}
READERS = ("prod1", "prodcand1", "choice1", "br")
N_CTX_REL = (1, 2)  # relations 2 and 3: held-out contexts of the Part B directions
COND = {
    "D": {"op": "D25", "pos": "desc", "layers": BAND},
    "ALL": {"op": "J", "pos": "all", "layers": BAND},
    "ALL-wide": {"op": "J", "pos": "all", "layers": WIDE},
    "LL@ALL": {"op": "LL", "pos": "all", "layers": BAND, "match": "ALL"},
    "NB@ALL": {"op": "NB", "pos": "all", "layers": BAND, "match": "ALL"},
    "PX|24-39": {"op": "PX", "pos": "all", "layers": BAND, "secondary": True},
    "PX|24-59": {"op": "PX", "pos": "all", "layers": WSB, "secondary": True},
    "PX|24-47": {"op": "PX", "pos": "all", "layers": WIDE, "secondary": True},
    "PXu|24-39": {"op": "PX", "pos": "all", "layers": BAND, "secondary": True, "unit": True},
}
PRIMARY = ["D", "ALL", "ALL-wide", "LL@ALL", "NB@ALL"]
SECONDARY = ["PX|24-39", "PX|24-59", "PX|24-47", "PXu|24-39"]
STEPS = ["clean"] + PRIMARY + ["partB"] + SECONDARY
SMOKE_N = 2
NB_CHUNK = 16384


def _imp():
    """run24/25/26/27 probes, imported with Modal hidden (none is modified)"""
    d = CODE if os.path.isdir(CODE) else str(_HERE.parent)
    if d not in sys.path:
        sys.path.insert(0, d)
    real = sys.modules.get("modal")
    sys.modules["modal"] = None
    try:
        import run24_probe as P24
        import run25_probe as P25
        import run26_probe as P26
        import run27_probe as P27
    finally:
        if real is not None:
            sys.modules["modal"] = real
        else:
            sys.modules.pop("modal", None)
    return P24, P25, P26, P27


def coords2(h, vB, vBp):
    """least-squares coordinates (c_B, c_B') of h on the two vectors (V^+ h for V = [vB, vB']); broadcasting over leading dims"""
    g11, g12, g22 = (vB * vB).sum(-1), (vB * vBp).sum(-1), (vBp * vBp).sum(-1)
    r1, r2 = (h * vB).sum(-1), (h * vBp).sum(-1)
    det = (g11 * g22 - g12 * g12).clamp_min(1e-12)
    return (g22 * r1 - g12 * r2) / det, (g11 * r2 - g12 * r1) / det


def proj_span(A, x, pad=None):
    """orthogonal projection of x [n, P, D] on the row span of A [n, k, D] (zero rows where pad [n, k] is True), float64 normal equations
    with the padded rows pinned to coefficient 0 -> [n, P, D] float32"""
    import torch

    Ad, xd = A.double(), x.double()
    G = Ad @ Ad.transpose(1, 2)
    k = G.shape[-1]
    eye = torch.eye(k, dtype=G.dtype, device=G.device)[None]
    if pad is not None:
        G = G + eye * pad.double()[..., None]
    G = G + eye * (1e-10 * G.diagonal(dim1=1, dim2=2).abs().amax(-1)[:, None, None].clamp_min(1e-30))
    coef = torch.linalg.solve(G, Ad @ xd.transpose(1, 2))  # [n, k, P]
    return (coef.transpose(1, 2) @ Ad).float()


def _run30(model_key: str, stage: str, cfg: dict, hf_vol, res_vol) -> dict:
    import hashlib

    import numpy as np
    import torch
    import transformers
    from jsp import tasks as T
    from jsp.ctx import token_batches
    from jsp.lens import LensOps
    from jsp.lm import LM, Batch

    P24, P25, P26, P27 = _imp()
    R2, R20, LLOP, R16 = P25._mods()
    torch.set_grad_enabled(False)
    t_start = time.time()
    spec = R2.MODELS[model_key]
    smoke = stage == "smoke"
    tag = str(cfg.get("tag", ""))
    t_max = float(cfg.get("t_max", T_MAX))
    t_hard = float(cfg.get("t_hard", T_HARD))
    steps = list(STEPS if cfg.get("steps") is None else cfg["steps"])
    out_path = Path(PATHS["results"]) / "lw600" / "run30" / model_key / f"{stage}{tag}" / "results.json"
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
    if cfg.get("load_kill"):  # budget watchdog: end the container if loading the model and the lens takes longer than load_kill s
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
    need = sorted(set(WSB) | {l for l in PB_LAYERS if l < int(lm.n_layers) - 1})
    if any(l not in lens_layers for l in need):
        raise RuntimeError(f"lens has no Jacobian at layers {[l for l in need if l not in lens_layers]}")
    ops = LensOps(lm, lens, cache_layers=4)
    dev, D = lm.device, lm.d_model
    tok = lm.tok
    pad_id = int(tok.pad_token_id)
    eos = {int(tok.eos_token_id), int(T.eot_token_id(lm))}
    AB = {"A": R2._single_ids(lm, ["A", " A"]), "B": R2._single_ids(lm, ["B", " B"])}
    ABI = sorted(set(AB["A"]) | set(AB["B"]))

    result = {"lw600": "run30_probe", "model_key": model_key, "model_id": spec["model_id"], "lens_rev": lens_rev, "stage": stage, "tag": tag,
              "cfg": cfg, "t_max": t_max, "t_hard": t_hard, "load_s": t_load, "d_model": int(D), "n_layers": int(lm.n_layers),
              "lens_layers": [lens_layers[0], lens_layers[-1], len(lens_layers)], "steps": steps, "row_names": ROW_NAMES + BR_NAMES,
              "conds_spec": {k: {kk: (vv if kk != "layers" else [vv[0], vv[-1]]) for kk, vv in v.items()} for k, v in COND.items()},
              "templates": {"STATE_Q": P25.STATE_Q, "REC_Q": P25.REC_Q, "BRF_Q": P25.BRF_Q, "PC_CHAT": P27.PC_CHAT, "DM": DM_TEMPLATES},
              "sha256": {n: hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest() for n, m in (("run24_probe", P24), ("run25_probe", P25),
                                                                                                  ("run26_probe", P26), ("run27_probe", P27))},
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

    # ---------------------------------------------------------------- items; Run 25's functions compiled into this run's namespace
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
          "LLA": None, "rnd_pair": None,  # swap_fn's LL and RND branches are not used (the controls run through ctrl_fn below)
          "DMV": DMV, "AJD": AJD, "PATCHV": PATCHV, "CL2": CL2, "dkeys": dkeys, "result": result, "D_LAYERS": D_LAYERS,
          "desc_span": P25.desc_span, "equal_dose": P25.equal_dose, "sig6": P25.sig6}
    if set(ns) != set(P27.NS_KEYS):
        raise RuntimeError(f"namespace keys differ from run27_probe.NS_KEYS: {sorted(set(ns) ^ set(P27.NS_KEYS))}")
    F = P27.r25_closures(ns, names=tuple(P27.R25_FUNCS) + ("surface_whole",))
    one, firsts, cloze_fixed, enc_ids, span_pos, split_shared, fx, add_row = (F[k] for k in ("one", "firsts", "cloze_fixed", "enc_ids", "span_pos",
                                                                                                "split_shared", "fx", "add_row"))
    batch_of, run_rows, posmask, row_tensors, swap_fn, d_builder, surface_whole = (F[k] for k in ("batch_of", "run_rows", "posmask", "row_tensors",
                                                                                                 "swap_fn", "d_builder", "surface_whole"))

    # >>> verbatim from run25_probe.py lines 382-403 (inside run25_probe._run25), unchanged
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
    # Part B references: the prod1|chat prompt with B' (or B) named in place of the description (Run 25's patch-source substitution)
    refkeys = []
    for n_, it in enumerate(items):
        t0_ = ROWS[INFO[n_]["rows"]["prod1|chat"]]["text"]
        i0 = t0_.lower().rfind(it["desc"].lower())
        for nm_, ent in (("prod1|chat|Bp", it["bp"]), ("prod1|chat|B", it["bridge"])):
            k_ = add_row(n_, nm_, "fprod", t0_[:i0] + ent + t0_[i0 + len(it["desc"]):], "chat", desc=ent, rel=0)
            INFO[n_]["rows"][nm_] = k_
            refkeys.append(k_)
    result.update({"ids": ids, "n": len(items), "groups": {inf["id"]: [inf["group"], inf["category"]] for inf in INFO},
                   "rows": {str(r["key"]): {"item": INFO[r["item"]]["id"], "name": r["name"], "n_desc": len(r["desc"]), "n_ids": len(r["ids"]),
                                            "desc_last": r["desc"][-1], "final": r["final"]} for r in ROWS},
                   "examples": {k: ROWS[v]["text"] for k, v in INFO[0]["rows"].items()} if INFO else {}})
    pref = {}
    for inf in INFO:
        R_ = inf["rows"]
        pref[inf["id"]] = {}
        for fmt in FMTS:
            a_ = ROWS[R_[f"prod1|{fmt}"]]
            e_ = a_["desc"][-1] + 1
            for nm_ in ("pc", "ch"):
                pref[inf["id"]][f"{nm_}|{fmt}"] = int(all(ROWS[R_[f"{nm_}{o}|{fmt}"]]["desc"] == a_["desc"] and ROWS[R_[f"{nm_}{o}|{fmt}"]]["ids"][:e_] == a_["ids"][:e_]
                                                          for o in (0, 1)))
    result["checks"]["prefix_identity"] = {"counts": {k: int(sum(v[k] for v in pref.values())) for k in ("pc|raw", "pc|chat", "ch|raw", "ch|chat")},
                                           "n": len(INFO), "per_item": pref}
    log(f"loaded {model_key} lens {lens_rev} in {t_load:.0f}s; {len(items)} items, {len(dkeys)} reader prompts (Run 27's) + {len(brkeys)} bridge reports + "
        f"{len(refkeys)} Part B references; steps {steps}; prefix identity with prod1 through the description (items): "
        f"{result['checks']['prefix_identity']['counts']} of {len(INFO)}")
    bad = [i for i, v in pref.items() if not (v["pc|raw"] and v["pc|chat"])]
    if bad:
        result.setdefault("errors", {})["setup"] = f"prodcand1's prefix differs from prod1's through the description for {bad}"
        save()
        raise RuntimeError(result["errors"]["setup"])
    save()
    if cfg.get("rows_only"):
        result["done"] = True
        save()
        return json.loads(json.dumps(result, default=lambda o: o.item() if hasattr(o, "item") else (o.tolist() if hasattr(o, "tolist") else str(o))))

    # ---------------------------------------------------------------- atom tables: unit J atoms (24-47), LL atoms, unnormalised J-lens vectors (24-59)
    t0 = time.time()
    uid = sorted({INFO[n_][k] for n_ in range(len(INFO)) for k in ("tB", "tBp", "tC", "tCp")})
    UPOS.update({t: j for j, t in enumerate(uid)})
    uid_t = torch.as_tensor(uid, device=dev)
    ATOM.update({l: ops.atoms(l, uid_t).float().contiguous() for l in sorted(set(BAND) | set(WIDE))})
    LLA = LLOP.ll_atoms(ops, uid_t[:, None])[:, 0].float().contiguous()
    VPX = {l: ops.atoms(l, uid_t, unit=False).float().contiguous() for l in WSB}
    VPXU = {l: ops.atoms(l, uid_t).float().contiguous() for l in BAND}  # unit atoms (PXu)
    result["cos_uB_uBp"] = {inf["id"]: {str(l): round(float((ATOM[l][UPOS[inf["tB"]]] * ATOM[l][UPOS[inf["tBp"]]]).sum()), 4) for l in (24, 32, 39, 47)}
                            for inf in INFO}
    result["vpx_norm_ratio"] = {inf["id"]: {str(l): round(float(VPX[l][UPOS[inf["tBp"]]].norm() / VPX[l][UPOS[inf["tB"]]].norm()), 4) for l in (24, 39, 47, 59)}
                                for inf in INFO}
    result["seconds"]["atoms"] = time.time() - t0
    # >>> verbatim from run25_probe.py lines 561-561 (inside run25_probe._run25), unchanged
    FGEN = {k_: (F_MAX_NEW, lambda txt, r: R20.state_done(txt, 1)) for k_ in ("fbr", "fprod")}
    # <<< verbatim

    # ---------------------------------------------------------------- edit operators of this run, the applied-edit log and the Part B observers
    REC: dict = {}  # cond -> {(row key, layer): a at every position of the prompt, step 0} (the J arms' equal-norm schedule)
    CAP: dict = {}  # label -> {(item, layer): [2, D] float32} (prod1|chat rows and the references, step 0; pos 0 last description/entity token, pos 1 final)

    def ctrl_fn(l: int, kind: str, mask, idx, rows_, diag, recsrc):
        """equal-norm control at every masked position: d = equal_dose(a_ALL, u_B, u_B', x), x = LL(B') - LL(B) or u_C' - u_C; a_ALL the ALL
        arm's recorded a at the same prompt, layer and position (positions beyond the prompt: the control stream's own a)"""
        dX = (LLA[idx["tBp"]] - LLA[idx["tB"]]) if kind == "LL" else (ATOM[l][idx["tCp"]] - ATOM[l][idx["tC"]])
        Tn = mask.shape[1]

        def fn(resid):
            if resid.shape[1] != Tn:
                return resid
            sel = mask.nonzero(as_tuple=False)
            if sel.numel() == 0:
                return resid
            r_ = sel[:, 0]
            h = resid[sel[:, 0], sel[:, 1]].float()
            uB, uBp = ATOM[l][idx["tB"]][r_], ATOM[l][idx["tBp"]][r_]
            a = (h * uB).sum(-1)
            tgt = a.clone()
            n_own = {}
            for j, r in enumerate(rows_):
                pm = (r_ == j).nonzero(as_tuple=False)[:, 0]
                src = recsrc.get((r["key"], l))
                if src is None:
                    raise RuntimeError(f"no recorded ALL schedule for row {r['key']} at layer {l}")
                n0 = min(int(src.shape[0]), int(pm.shape[0]))
                tgt[pm[:n0]] = src[:n0].to(tgt.dtype)
                n_own[j] = int(pm.shape[0]) - n0
            d = P25.equal_dose(tgt, uB, uBp, dX[r_])
            if diag is not None:
                hn = h.norm(dim=-1).clamp_min(1e-9)
                dn = d.norm(dim=-1)
                for j, r in enumerate(rows_):
                    pm = r_ == j
                    if bool(pm.any()):
                        diag.setdefault(str(r["key"]), {})[str(l)] = [sig6((a[pm] / hn[pm]).mean()), sig6(a[pm].abs().mean()), sig6((dn[pm] / hn[pm]).mean()),
                                                                     sig6(dn[pm].mean()), sig6(hn[pm].mean()), round(float((a[pm] > 0).float().mean()), 4), n_own[j]]
            out_ = resid.clone()
            out_[sel[:, 0], sel[:, 1]] = (h + d).to(resid.dtype)
            return out_

        return fn

    def clean_coords(b, idx, layers, VT) -> dict:
        """a clean forward of the current sequences: (c_B, c_B') = V^+ h at every position and band layer, V the unnormalised J-lens vectors"""
        CC = {}

        def obs(l):
            vB, vBp = VT[l][idx["tB"]][:, None, :], VT[l][idx["tBp"]][:, None, :]

            def fn(resid):
                cB, cBp = coords2(resid.float(), vB, vBp)
                CC[l] = torch.stack([cB, cBp], -1)
                return resid

            return fn

        lm.run(b, edits=[(l, obs(l)) for l in layers])
        return CC

    def px_fn(l: int, mask, idx, rows_, CCl, diag, VT):
        """Gurnee et al.'s lens-coordinate patch, clamped: h <- h + V (sigma(c_clean) - c) at every masked position"""
        Tn = mask.shape[1]
        vBa, vBpa = VT[l][idx["tB"]], VT[l][idx["tBp"]]

        def fn(resid):
            if resid.shape[1] != Tn:
                return resid
            sel = mask.nonzero(as_tuple=False)
            if sel.numel() == 0:
                return resid
            r_ = sel[:, 0]
            h = resid[sel[:, 0], sel[:, 1]].float()
            vB, vBp = vBa[r_], vBpa[r_]
            cB, cBp = coords2(h, vB, vBp)
            t_ = CCl[sel[:, 0], sel[:, 1]]
            d = (t_[:, 1] - cB)[:, None] * vB + (t_[:, 0] - cBp)[:, None] * vBp
            if diag is not None:
                hn = h.norm(dim=-1).clamp_min(1e-9)
                dn = d.norm(dim=-1)
                aB = cB * vB.norm(dim=-1)
                cB2, cBp2 = coords2(h + d, vB, vBp)  # the clamp check (float32, before the cast): the new coordinates are the swapped clean ones
                err = torch.maximum((cB2 - t_[:, 1]).abs(), (cBp2 - t_[:, 0]).abs())
                for j, r in enumerate(rows_):
                    pm = r_ == j
                    if bool(pm.any()):
                        diag.setdefault(str(r["key"]), {})[str(l)] = [sig6((aB[pm] / hn[pm]).mean()), sig6(aB[pm].abs().mean()), sig6((dn[pm] / hn[pm]).mean()),
                                                                     sig6(dn[pm].mean()), sig6(hn[pm].mean()), round(float((cB[pm] > cBp[pm]).float().mean()), 4),
                                                                     sig6(err[pm].max() / t_[pm].abs().max().clamp_min(1e-9))]
            out_ = resid.clone()
            out_[sel[:, 0], sel[:, 1]] = (h + d).to(resid.dtype)
            return out_

        return fn

    def logged(fn, l: int, rows_, mask, store):
        """wraps an edit: logs the applied edit (out - in at the masked positions, as applied) per row: n positions, mean and max
        ||delta|| / ||h||, ||delta|| / ||h|| at position 0, mean ||delta||"""
        Tn = mask.shape[1]

        def f2(resid):
            out = fn(resid)
            if resid.shape[1] != Tn:
                return out
            sel = mask.nonzero(as_tuple=False)
            if sel.numel() == 0:
                return out
            h = resid[sel[:, 0], sel[:, 1]].float()
            dd = (out[sel[:, 0], sel[:, 1]].float() - h).norm(dim=-1)
            rr = dd / h.norm(dim=-1).clamp_min(1e-9)
            for j, r in enumerate(rows_):
                pm = sel[:, 0] == j
                if bool(pm.any()):
                    p0 = pm & (sel[:, 1] == 0)
                    store.setdefault(str(r["key"]), {})[str(l)] = [int(pm.sum()), sig6(rr[pm].mean()), sig6(rr[pm].max()),
                                                                   sig6(rr[p0].mean()) if bool(p0.any()) else None, sig6(dd[pm].mean())]
            return out

        return f2

    def cap_obs(rows_, Tn: int, label_of: dict):
        """observers at layers 16-63 (after any edit at that layer): the residual at the last description (entity) token and the final token
        of the prod1|chat rows and the reference rows, into CAP[label]"""
        js = [j for j, r in enumerate(rows_) if r["name"] in label_of]
        if not js:
            return []
        jj = torch.as_tensor(js, device=dev)
        pp = torch.as_tensor([[rows_[j]["desc"][-1], rows_[j]["final"]] for j in js], device=dev)

        def obs(l):
            def fn(resid):
                if resid.shape[1] != Tn:
                    return resid
                h = resid[jj[:, None], pp].float()
                for q, j in enumerate(js):
                    CAP.setdefault(label_of[rows_[j]["name"]], {})[(rows_[j]["item"], l)] = h[q].clone()
                return resid

            return fn

        return [(l, obs(l)) for l in PB_LAYERS]

    def cond_builder(name: str, diag: dict, eff: dict):
        sp = COND[name]
        layers = sp["layers"]
        inner = d_builder(P25.parse_d("D|J|x1"), diag) if sp["op"] == "D25" else None
        if sp["op"] == "J":
            REC[name] = {}

        def build(rows_, b, step):
            Tn = b.ids.shape[1]
            idx = row_tensors(rows_)
            mk = posmask(rows_, [list(r["desc"]) for r in rows_], Tn) if sp["pos"] == "desc" else b.attn.bool()
            dg = diag if step == 0 else None
            if sp["op"] == "D25":
                eds = inner(rows_, b, step)
            elif sp["op"] == "J":
                eds = [(l, swap_fn(l, "J", mk, idx, rows_, dg, REC[name] if step == 0 else None, None)) for l in layers]
            elif sp["op"] in ("LL", "NB"):
                eds = [(l, ctrl_fn(l, sp["op"], mk, idx, rows_, dg, REC[sp["match"]])) for l in layers]
            elif sp["op"] == "PX":
                VT = VPXU if sp.get("unit") else VPX
                CC = clean_coords(b, idx, layers, VT)
                eds = [(l, px_fn(l, mk, idx, rows_, CC[l], dg, VT)) for l in layers]
            else:
                raise KeyError(sp["op"])
            if step == 0:
                eds = [(l, logged(f, l, rows_, mk, eff)) for l, f in eds] + cap_obs(rows_, Tn, {"prod1|chat": name})
            return eds

        return build

    def r30_record(o: dict, n_: int) -> dict:
        info = INFO[n_]
        R_ = info["rows"]
        sets = info["rel"][0]["sets"]
        rec = {}
        for fmt in FMTS:  # Run 27's record, unchanged
            k = R_[f"prod1|{fmt}"]
            rec[f"prod1|{fmt}"] = {"code": code_prod(R20, o[k].get("text", ""), sets), "lo": o[k]["lo"], "lo_c": o[k].get("lo_c"), "top": o[k]["top"],
                                   "text": o[k].get("text", ""), "stop": o[k].get("stop")}
            ks = [R_[f"pc{q}|{fmt}"] for q in (0, 1)]
            rec[f"prodcand1|{fmt}"] = {"code": [code_prod(R20, o[k].get("text", ""), sets) for k in ks], "lo": [o[k]["lo"] for k in ks],
                                       "lo_c": [o[k].get("lo_c") for k in ks], "top": [o[k]["top"] for k in ks], "text": [o[k].get("text", "") for k in ks],
                                       "stop": [o[k].get("stop") for k in ks]}
            kc = [R_[f"ch{q}|{fmt}"] for q in (0, 1)]
            rec[f"choice1|{fmt}"] = {"z": [o[k]["z"] for k in kc], "mass": [o[k]["mass"] for k in kc], "top": [o[k]["top"] for k in kc],
                                     "top_s": [tok.decode([o[k]["top"]]) for k in kc]}
        k = R_["br|chat"]
        rec["br|chat"] = {"code": code_prod(R20, o[k].get("text", ""), info["sets_br"]), "lo": o[k]["lo"], "lo_c": o[k].get("lo_c"), "top": o[k]["top"],
                          "text": o[k].get("text", ""), "stop": o[k].get("stop")}
        return rec

    def score(rec: dict, rd: str):
        return rec["br|chat"]["lo"] if rd == "br" else P27.score_of(rec[f"{rd}|chat"], rd)

    def quick(per: dict) -> dict:
        cl = result.get("clean") or {}
        flip = {"prod1": float(np.mean([per[i]["prod1|chat"]["code"] == "fBp" for i in per])),
                "prodcand1": float(np.mean([c == "fBp" for i in per for c in per[i]["prodcand1|chat"]["code"]])),
                "choice1": float(np.mean([(score(per[i], "choice1") or 0) > 0 for i in per])),
                "br": float(np.mean([per[i]["br|chat"]["code"] == "Bp" for i in per]))}
        clo = {}
        for rd in READERS:
            pairs = [(score(per[i], rd), score(cl[i], rd)) for i in per if i in cl]
            pairs = [(a, c) for a, c in pairs if a is not None and c is not None]
            den = float(np.mean([-c for _, c in pairs])) if pairs else float("nan")
            clo[rd] = round(float(np.mean([a - c for a, c in pairs])) / den, 4) if pairs and den > 0 else None
        return {"flip": {k: round(v, 4) for k, v in flip.items()}, "closure": clo}

    def gate_of(cl: dict) -> dict:
        rows_g = {}
        for i, c in cl.items():
            z = c["choice1|chat"]["z"]
            rows_g[i] = {"prod1|chat": int(c["prod1|chat"]["code"] == "fB"), "choice1|chat": int(z[0] > 0 and z[1] < 0),
                         "prodcand1|chat": int(all(x == "fB" for x in c["prodcand1|chat"]["code"])), "br|chat": int(c["br|chat"]["code"] == "B")}
        keys = ["prod1|chat", "choice1|chat", "prodcand1|chat"]  # Run 27's gate (chat); br is reported, not gated
        kept = [i for i in ids if i in rows_g and all(rows_g[i][k] for k in keys)]
        return {"rows": rows_g, "counts": {k: int(sum(g[k] for g in rows_g.values())) for k in keys + ["br|chat"]}, "kept": kept, "n_kept": len(kept),
                "n": len(rows_g), "gate_keys": keys}

    def dl_of(eff: dict, layers) -> dict:
        out = {}
        for l in layers:
            vals = [v[str(l)] for v in eff.values() if str(l) in v]
            if vals:
                out[l] = [round(float(np.mean([x[1] for x in vals])), 4), round(float(np.mean([x[0] for x in vals])), 1)]
        return out

    def run_clean() -> None:
        t_c = time.time()

        def clean_builder(rows_, b, step):
            return cap_obs(rows_, b.ids.shape[1], {"prod1|chat": "clean"}) if step == 0 else []

        o = run_rows(dkeys, clean_builder, gen=FGEN, deadline=t_hard)
        o.update(run_rows(brkeys, clean_builder, gen=FGEN, deadline=t_hard))
        result["clean"] = {INFO[n_]["id"]: r30_record(o, n_) for n_ in range(len(INFO))}
        result["gate"] = gate_of(result["clean"])
        if any(o[k].get("stop") == "t_hard" for k in dkeys + brkeys if "stop" in o[k]):
            result["skipped"].append(["clean", "generation steps after t_hard"])
        result["seconds"].setdefault("conds", {})["clean"] = time.time() - t_c
        g = result["gate"]
        log(f"clean: answers f(B) / names B (items) {g['counts']}; gate keeps {g['n_kept']} of {g['n']}; median A/B mass "
            f"{np.median([m for v in result['clean'].values() for m in v['choice1|chat']['mass']]):.4f} ({time.time() - t_c:.0f}s)")
        save()

    def run_cond(name: str) -> None:
        sp = COND[name]
        if sp.get("match") and not REC.get(sp["match"]):
            raise RuntimeError(f"{name}: the {sp['match']} arm has not run (no equal-norm schedule)")
        t_c = time.time()
        diag, eff = {}, {}
        bld = cond_builder(name, diag, eff)
        o = run_rows(dkeys, bld, gen=FGEN, deadline=t_hard)
        o.update(run_rows(brkeys, bld, gen=FGEN, deadline=t_hard))
        per = {INFO[n_]["id"]: r30_record(o, n_) for n_ in range(len(INFO))}
        result["conds"][name] = per
        result["diag"][name] = diag
        result["eff"][name] = eff
        if any(o[k].get("stop") == "t_hard" for k in dkeys + brkeys if "stop" in o[k]):
            result["skipped"].append([name, "generation steps after t_hard"])
        q_ = quick(per)
        result.setdefault("quick", {})[name] = q_
        result["seconds"].setdefault("conds", {})[name] = time.time() - t_c
        ls = [l for l in (24, 28, 32, 36, 39, 47, 59) if l in sp["layers"]]
        log(f"{name}: flips {q_['flip']} closures {q_['closure']}; applied ||delta||/||h|| [mean, positions per prompt] by layer {dl_of(eff, ls)} "
            f"({time.time() - t_c:.0f}s)")
        if PB.get("ready"):
            pb_project([name])
        save()

    # ---------------------------------------------------------------- Part B
    PB: dict = {}

    def JL(l: int):
        return ops.J(l) if l in lens_layers else None  # None: the identity (layer 63, the final layer)

    def atoms_at(l: int, ids_t, unit=True):
        v = ops.W[ids_t].float() * ops.g
        J_ = JL(l)
        if J_ is not None:
            v = v @ J_
        return v / v.norm(dim=-1, keepdim=True).clamp_min(1e-12) if unit else v

    def pb_setup() -> None:
        t0_ = time.time()
        # references
        oref = run_rows(refkeys, lambda rows_, b, step: cap_obs(rows_, b.ids.shape[1], REF_NAMES) if step == 0 else [], gen=None)
        result["partB_ref_top"] = {ROWS[k]["name"] + "|" + INFO[ROWS[k]["item"]]["id"]: tok.decode([oref[k]["top"]]) for k in refkeys}
        # held-out difference-of-means directions at layers 16-63, both position classes
        ctx_rows = []
        for n_, it in enumerate(items):
            for e_i, ent in enumerate((it["bridge"], it["bp"])):
                users = [tpl.replace("{X}", ent) for tpl in DM_TEMPLATES] + [P25.STATE_Q.format(q=fx(it["relations"][r]["q"], ent)) for r in N_CTX_REL]
                for u in users:
                    txt = lm.chat(u)
                    i0 = txt.rfind(ent)
                    sp_ = span_pos(txt, i0, i0 + len(ent))
                    if i0 < 0 or not sp_:
                        raise RuntimeError(f"Part B context: {ent!r} not found in {u!r}")
                    ids_ = enc_ids(txt)
                    ctx_rows.append((n_, e_i, ids_, [sp_[-1], len(ids_) - 1]))
        N, LB = len(items), len(PB_LAYERS)
        S = torch.zeros(N, 2, LB, 2, D, dtype=torch.float32, device=dev)
        cnt = torch.zeros(N, 2, dtype=torch.float32)
        for g_ in token_batches(lm, [tok.decode(x[2]) for x in ctx_rows], max_tokens=8000, max_rows=256):
            rr = [ctx_rows[q] for q in g_]
            bb = batch_of([x[2] for x in rr])
            cp = torch.as_tensor([x[3] for x in rr], device=dev)
            ro = lm.run(bb, capture=PB_LAYERS, capture_pos=cp)
            for li, l in enumerate(PB_LAYERS):
                hc = ro.acts[l].float()
                for q, x in enumerate(rr):
                    S[x[0], x[1], li] += hc[q]
            for x in rr:
                cnt[x[0], x[1]] += 1
            del bb, ro
        n_ctx = len(DM_TEMPLATES) + len(N_CTX_REL)
        if not bool((cnt == n_ctx).all()):
            raise RuntimeError(f"Part B contexts: counts {cnt.tolist()} (expected {n_ctx})")
        DMd = (S[:, 1] - S[:, 0]) / n_ctx  # [N, LB, 2, D]: mean h(B') - mean h(B)
        del S
        result["seconds"]["partB_dirs"] = time.time() - t0_
        # neighbourhoods and splits, layer by layer
        t1_ = time.time()
        valid = ops.valid
        S_E = []
        for inf in INFO:
            sb = [inf["tB"]] + [t for t in surface_whole(inf["bridge"]) if t != inf["tB"]]
            sbp = [inf["tBp"]] + [t for t in surface_whole(inf["bp"]) if t != inf["tBp"]]
            S_E.append((sb[: P25.SURF_MAX], sbp[: P25.SURF_MAX]))
        OKE = []
        for n_, inf in enumerate(INFO):
            pair = []
            for e_i in (0, 1):
                m_ = valid.clone()
                lo_ = sorted(set(S_E[n_][1 - e_i]) - set(S_E[n_][e_i]))
                if lo_:
                    m_[torch.as_tensor(lo_, device=dev)] = False
                pair.append(m_)
            OKE.append(pair)
        own_all = [t for n_ in range(N) for e_i in (0, 1) for t in S_E[n_][e_i]]
        off, o_ = {}, 0
        for n_ in range(N):
            for e_i in (0, 1):
                off[(n_, e_i)] = (o_, o_ + len(S_E[n_][e_i]))
                o_ += len(S_E[n_][e_i])
        ct = torch.as_tensor(own_all, device=dev)
        DJ2 = torch.zeros_like(DMd)
        DJT = torch.zeros_like(DMd)
        info_l = {"rank_union": {}, "n_union": {}, "e_J2": {}, "e_Jt": {}, "cos_d_du": {}, "orth_err": {}, "tau_n": {}}
        for li, l in enumerate(PB_LAYERS):
            J_ = JL(l)
            U = atoms_at(l, ct)  # [n_own, D] unit
            cos = torch.empty(len(own_all), ops.V, device=dev, dtype=torch.float32)
            for s in range(0, ops.V, NB_CHUNK):
                A_ = ops.W[s : s + NB_CHUNK].float() * ops.g
                if J_ is not None:
                    A_ = A_ @ J_
                cos[:, s : s + NB_CHUNK] = (U @ A_.T) / A_.norm(dim=-1).clamp_min(1e-12)[None, :]
                del A_
            unions = []
            for n_ in range(N):
                u_ = []
                for e_i in (0, 1):
                    a0, a1 = off[(n_, e_i)]
                    cr = cos[a0:a1]
                    nb = P26.pick_neighbours(cr[0], cr.max(0).values, OKE[n_][e_i], S_E[n_][e_i], ks=(1,))
                    info_l["tau_n"].setdefault(INFO[n_]["id"], {}).setdefault(str(l), []).append([nb["n_tau_all"], len(nb["tau"])])
                    u_ += [t for t in nb["tau"] if t not in u_]
                unions.append(u_)
            del cos
            kmax = max(len(x) for x in unions)
            A = torch.zeros(N, kmax, D, dtype=torch.float32, device=dev)
            padm = torch.ones(N, kmax, dtype=torch.bool, device=dev)
            flat = torch.as_tensor([t for x in unions for t in x], device=dev)
            at = atoms_at(l, flat)
            o2 = 0
            for n_, x in enumerate(unions):
                A[n_, : len(x)] = at[o2 : o2 + len(x)]
                padm[n_, : len(x)] = False
                o2 += len(x)
            del at
            dvec = DMd[:, li]  # [N, 2, D]
            A2 = torch.stack([atoms_at(l, torch.as_tensor([inf["tB"] for inf in INFO], device=dev)),
                              atoms_at(l, torch.as_tensor([inf["tBp"] for inf in INFO], device=dev))], 1)  # [N, 2, D]
            DJ2[:, li] = proj_span(A2, dvec)
            DJT[:, li] = proj_span(A, dvec, padm)
            rem = dvec - DJT[:, li]
            oe = ((A @ rem.transpose(1, 2)).abs().amax((1, 2)) / dvec.norm(dim=-1).amax(-1).clamp_min(1e-12))
            dn2 = dvec.pow(2).sum(-1).clamp_min(1e-30)
            du = A2[:, 1] - A2[:, 0]
            info_l["n_union"][str(l)] = [len(x) for x in unions]
            info_l["e_J2"][str(l)] = (DJ2[:, li].pow(2).sum(-1) / dn2).tolist()
            info_l["e_Jt"][str(l)] = (DJT[:, li].pow(2).sum(-1) / dn2).tolist()
            info_l["cos_d_du"][str(l)] = ((dvec * du[:, None]).sum(-1) / (dvec.norm(dim=-1) * du.norm(dim=-1)[:, None]).clamp_min(1e-12)).tolist()
            info_l["orth_err"][str(l)] = float(oe.max())
            del A, padm
        PB.update({"DM": DMd, "J2": DJ2, "Jt": DJT, "ready": True})
        result["partB"] = {"layers": PB_LAYERS, "positions": ["last description/entity token", "final token"], "n_ctx": n_ctx,
                           "contexts": DM_TEMPLATES + [f"STATE_Q of relation {r + 1}" for r in N_CTX_REL], "S_E": [[list(a), list(b_)] for a, b_ in S_E],
                           "split": info_l, "proj": {}, "parts": ["full", "J2", "perp2", "Jt", "perpT"]}
        result["seconds"]["partB_split"] = time.time() - t1_
        med = {l: [round(float(np.median(np.asarray(info_l[k][str(l)], float).ravel())), 4) for k in ("e_J2", "e_Jt")]
               for l in (16, 24, 32, 40, 48, 56, 63) if str(l) in info_l["e_J2"]}
        log(f"Part B: directions at layers {PB_LAYERS[0]}-{PB_LAYERS[-1]} from {n_ctx} held-out contexts ({result['seconds']['partB_dirs']:.0f}s); "
            f"neighbourhood union size median by layer 24/40/63 {[int(np.median(info_l['n_union'][str(l)])) for l in (24, 40, 63) if str(l) in info_l['n_union']]}; "
            f"energy share of d inside span J2 / Jt (median) {med}; max orthogonality error {max(info_l['orth_err'].values()):.2e} ({time.time() - t1_:.0f}s)")
        pb_project(list(CAP))

    def pb_project(labels) -> None:
        if not PB.get("ready"):
            return
        N, LB = len(items), len(PB_LAYERS)
        for lab in labels:
            st = CAP.get(lab)
            if not st:
                continue
            H = torch.full((N, LB, 2, D), float("nan"), dtype=torch.float32, device=dev)
            for (n_, l), v in st.items():
                H[n_, PB_LAYERS.index(l)] = v
            pf, pj, pt = (H * PB["DM"]).sum(-1), (H * PB["J2"]).sum(-1), (H * PB["Jt"]).sum(-1)
            pr = {"full": pf, "J2": pj, "perp2": pf - pj, "Jt": pt, "perpT": pf - pt}
            result["partB"]["proj"][lab] = {k: [[[sig6(x) for x in pos_] for pos_ in lay] for lay in v.cpu().tolist()] for k, v in pr.items()}
            del H
            CAP[lab] = {}

    # ---------------------------------------------------------------- the run
    for st in steps:
        if time.time() - t_start > t_max:
            result["skipped"].append([st, "t_max"])
            continue
        try:
            if st == "clean":
                run_clean()
            elif st == "partB":
                pb_setup()
                save()
            else:
                run_cond(st)
        except Exception as e:  # noqa: BLE001
            import traceback

            result.setdefault("errors", {})[st] = traceback.format_exc()[-3000:]
            log(f"{st}: ERROR {type(e).__name__}: {str(e)[:300]}")
            save()
    if result["skipped"]:
        log(f"skipped {len(result['skipped'])}: {result['skipped'][:6]}")
    result["done"] = True
    save()
    log(f"saved {out_path}, wall {result['wall_s'] / 60:.1f} min, usd est {result['usd_est']:.2f}")
    return json.loads(json.dumps(result, default=lambda o: o.item() if hasattr(o, "item") else (o.tolist() if hasattr(o, "tolist") else str(o))))


# ======================================================================================================= Modal app (Run 27's image)
if modal is not None:
    app = modal.App(os.environ.get("LW600_APP30", APP))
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
        .add_local_file(str(WS / ITEMS_F_REL), PATHS["items_f"])
    )
    SECRETS = [modal.Secret.from_name("huggingface-secret")]

    @app.function(image=_img, gpu="H100", volumes={"/cache": hf_vol, "/results": res_vol}, secrets=SECRETS,
                  timeout=MODAL_TIMEOUT_S, startup_timeout=STARTUP_TIMEOUT_S, memory=98304, cpu=8, scaledown_window=2)
    def run30(model_key: str, stage: str, cfg_json: str = "{}") -> dict:
        """Run 30: D, ALL, ALL-wide, LL@ALL, NB@ALL (+ paper-exact PX arms) on prod1, prodcand1, choice1 and br (chat), and Part B"""
        return _run30(model_key, stage, json.loads(cfg_json or "{}"), hf_vol, res_vol)
