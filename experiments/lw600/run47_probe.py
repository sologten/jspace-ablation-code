"""lw600 Run 47: Run 45's clamped exchange on a second model, Gemma-3-27B-it with the released J-lens (model key gemma27). Pre-registered in
LW600_prereg_run47.md (binding). One container per call: app lw600-r47, function run47.

What is reused, unmodified, by import (modal blocked while importing):
  run45_probe.py  BANK (property bank, order), skip_prop (word-overlap skip rule), build45 (PROP prompts), select_units (unit rule),
                  strength_cc (strength rule: a = 2 is IX2), smoke_ids, VALID_MASS, ZMIN
  run43_probe.py  YN43, build_user (prod, br, let, yn, ch rows), code_yn, code_let; and, compiled from _run43's own source exactly as Run 45
                  does, add43 (row construction), read43 (readers), rec43 (Run 43's codes) and pos_mask43 (set N)
  run30_probe.py  clean_coords, px_fn, logged (Run 30's operator, compiled from the unmodified file, as in Runs 43 and 45)
  run25/27_probe  r25_closures: one, firsts, enc_ids, span_pos, split_shared, run_rows, row_tensors, read0
What is written new here, because Run 45 hard-codes Qwen:
  bands           WS 24-57, EARLY 24-38, LATE 39-57 (Run 45: 24-59, 24-39, 40-59), each cut to the lens's layers if it lacks any (recorded)
  item block      Run 43's / Run 45's block (marked below) with one() replaced by a non-raising form: an item is usable only if B and B' are
                  each one token with a leading space (the lens-table form, Run 25's one()); unusable items are skipped and listed. The
                  control entities C, C' are not used by any Run 47 arm; if one is not a single token its first leading-space token stands
                  in for the lens-table index (recorded in c_fallback)
  arms / readers  IX|WS, IX|EARLY, IX|LATE (a = 1), IX2|WS (a = 2), set N. Readers: PROP C{j}|D, C{j}|N (Np clean only), prod1|D, prod1|N,
                  br|D, let|D, yn0|D, yn1|D, ch0|D, ch1|D, and the gate row prod1|Np. Run 45's LETYN, IDYN, IXS and IX4 are not run.
  coordinates     not logged (no reading uses them)
  time guard      a step is not started after t_max, nor if the slowest step so far would end after t_hard
No <think> handling exists in the reused code paths (lm.chat passes enable_thinking=False and falls back for templates without it; Gemma's has
none). Results under /lw600/run47/<model>/<stage><tag>/results.json on paperA-results, saved after every step. Launcher run47_launch.py,
analysis run47_analyze.py.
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
APP = "lw600-r47"
MODEL_KEY = "gemma27"
T_MAX, T_HARD, STARTUP_TIMEOUT_S = 1440.0, 1520.0, 90
MODAL_TIMEOUT_S = int(os.environ.get("LW600_TIMEOUT47", "1680"))
BANDS_PRE = {"WS": list(range(24, 58)), "EARLY": list(range(24, 39)), "LATE": list(range(39, 58))}
# arm -> (strength a, position set, band); run in the pre-registration's order
ARMS = {"IX|WS": (1.0, "N", "WS"), "IX|EARLY": (1.0, "N", "EARLY"), "IX|LATE": (1.0, "N", "LATE"), "IX2|WS": (2.0, "N", "WS")}
STEPS = ["clean1", "clean2", "IX|WS", "IX|EARLY", "IX|LATE", "IX2|WS"]
R30_FUNCS = ("clean_coords", "px_fn", "logged")
R43_FUNCS = ("add43", "read43", "rec43", "pos_mask43")
ANCHOR_NAMES = ["prod1|D", "prod1|N", "br|D", "let|D", "yn0|D", "yn1|D", "ch0|D", "ch1|D"]


def cut_bands(lens_layers) -> tuple:
    """the pre-registered bands cut to the layers the lens covers: (bands, {band: [missing layers]})"""
    have = set(int(l) for l in lens_layers)
    out, miss = {}, {}
    for k, v in BANDS_PRE.items():
        out[k] = [l for l in v if l in have]
        m_ = [l for l in v if l not in have]
        if m_:
            miss[k] = m_
    return out, miss


def one_or_none(tok, w: str):
    """Run 25's one() without the raise: the id of ' ' + w if that is one token, else None"""
    t_ = tok(" " + w, add_special_tokens=False).input_ids
    return int(t_[0]) if len(t_) == 1 else None


def first_tok(tok, w: str) -> int:
    return int(tok(" " + w, add_special_tokens=False).input_ids[0])


def usable_split(tok, items: list) -> tuple:
    """(usable items, [[id, reason]]): usable iff B and B' are each one token with a leading space"""
    ok, bad = [], []
    for it in items:
        why = [f"{k} {it[k]!r} is not one token with a leading space" for k in ("bridge", "bp") if one_or_none(tok, it[k]) is None]
        if why:
            bad.append([it["id"], "; ".join(why)])
        else:
            ok.append(it)
    return ok, bad


def _imp47():
    d = CODE if os.path.isdir(CODE) else str(_HERE.parent)
    if d not in sys.path:
        sys.path.insert(0, d)
    real = sys.modules.get("modal")
    sys.modules["modal"] = None
    try:
        import run43_probe as P43
        import run45_probe as P45
    finally:
        if real is not None:
            sys.modules["modal"] = real
        else:
            sys.modules.pop("modal", None)
    return P43, P45


def _run47(model_key: str, stage: str, cfg: dict, hf_vol, res_vol, lm=None, lens=None) -> dict:
    import hashlib

    import numpy as np
    import torch
    import transformers
    from jsp import tasks as T
    from jsp.ctx import token_batches
    from jsp.lens import LensOps
    from jsp.lm import LM, Batch

    P43, P45 = _imp47()
    P24, P25, P27, P30, P35 = P43._imp()
    R2, R20, LLOP, R16 = P25._mods()
    torch.set_grad_enabled(False)
    t_start = time.time()
    spec = R2.MODELS[model_key]
    smoke = stage == "smoke"
    tag = str(cfg.get("tag", ""))
    t_max = float(cfg.get("t_max", T_MAX))
    t_hard = float(cfg.get("t_hard", T_HARD))
    steps = list(STEPS if cfg.get("steps") is None else cfg["steps"])
    out_path = Path(PATHS["results"]) / "lw600" / "run47" / model_key / f"{stage}{tag}" / "results.json"
    log_lines: list = []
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
    if lm is None:
        lm = LM(spec["model_id"])
    if lens is None:
        lens, lens_rev = R2._load_lens(*spec["jlens"])
    else:
        lens_rev = "test"
    if wd is not None:
        wd.cancel()
    t_load = time.time() - t_start
    lens_layers = sorted(int(l) for l in lens.jacobians)
    BANDS, band_missing = cut_bands(lens_layers)
    if any(not v for v in BANDS.values()):
        raise RuntimeError(f"a band has no lens layer: {band_missing}")
    WSB = BANDS["WS"]
    ALL_L = sorted(set(l for v in BANDS.values() for l in v))
    ops = LensOps(lm, lens, cache_layers=4)
    dev, D = lm.device, lm.d_model
    tok = lm.tok
    pad_id = int(tok.pad_token_id)
    eos = {int(tok.eos_token_id), int(T.eot_token_id(lm))}
    AB = {"A": R2._single_ids(lm, ["A", " A"]), "B": R2._single_ids(lm, ["B", " B"])}
    ABI = sorted(set(AB["A"]) | set(AB["B"]))
    cuda = torch.cuda.is_available()

    def mem() -> float:
        return round(torch.cuda.max_memory_allocated() / 2**30, 2) if cuda else 0.0

    result = {"lw600": "run47_probe", "model_key": model_key, "model_id": spec["model_id"], "lens_rev": lens_rev, "stage": stage, "tag": tag, "cfg": cfg,
              "t_max": t_max, "t_hard": t_hard, "load_s": t_load, "d_model": int(D), "n_layers": int(lm.n_layers), "steps": steps,
              "lens_layers": [lens_layers[0], lens_layers[-1], len(lens_layers)], "band_missing": band_missing,
              "arms": {k: list(v) for k, v in ARMS.items()}, "bands": {k: [v[0], v[-1], len(v)] for k, v in BANDS.items()}, "bank": P45.BANK,
              "eos": sorted(eos), "ab_ids": AB,
              "sha256": {n: hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest() for n, m in (("run25_probe", P25), ("run27_probe", P27), ("run30_probe", P30),
                                                                                                  ("run35_probe", P35), ("run43_probe", P43), ("run45_probe", P45))},
              "checks": {}, "seconds": {}, "skipped": [], "log": log_lines, "clean1": {}, "clean2": {}, "units": {}, "conds": {}, "eff": {}, "eff_layer": {},
              "n1": {}, "clamp_err_max": {}, "clamp_err_layer": {}, "mem_gb": {}, "versions": {"torch": torch.__version__, "transformers": transformers.__version__}}

    def save() -> None:
        result["wall_s"] = time.time() - t_start
        result["usd_est"] = result["wall_s"] / 3600 * H100_USD_PER_HOUR
        R2._save_json(out_path, result)
        try:
            res_vol.commit()
        except Exception as e:  # noqa: BLE001
            print(f"res_vol.commit failed: {e!r}", flush=True)

    # ---------------------------------------------------------------- items
    FRAW = Path(cfg.get("items_path") or PATHS["items_f"]).read_bytes()
    result["items_f_sha256"] = hashlib.sha256(FRAW).hexdigest()
    allit = json.loads(FRAW)["items"]
    by_id = {it["id"]: it for it in allit}
    by_bridge: dict = {}
    for it in allit:
        by_bridge.setdefault(it["bridge"], it)
    ids0 = list(cfg.get("ids") or [it["id"] for it in allit])
    if smoke:
        ids0 = list(cfg.get("smoke_ids") or P45.smoke_ids(allit))
    items, unusable = usable_split(tok, [by_id[i] for i in ids0])
    ids = [it["id"] for it in items]
    result["ids_requested"] = ids0
    result["unusable"] = unusable
    ROWS: list = []
    INFO: list = []
    dkeys: list = []
    UPOS, ATOM, DMV, AJD, PATCHV, CL2 = {}, {}, {}, {}, {}, {}
    ns = {"torch": torch, "time": time, "Batch": Batch, "token_batches": token_batches, "lm": lm, "tok": tok, "dev": dev, "pad_id": pad_id,
          "eos": eos, "AB": AB, "ABI": ABI, "R2": R2, "t_start": t_start, "ROWS": ROWS, "INFO": INFO, "items": items, "UPOS": UPOS, "ATOM": ATOM,
          "LLA": None, "rnd_pair": None, "DMV": DMV, "AJD": AJD, "PATCHV": PATCHV, "CL2": CL2, "dkeys": dkeys, "result": result,
          "D_LAYERS": P25.D_LAYERS, "desc_span": P25.desc_span, "equal_dose": P25.equal_dose, "sig6": P25.sig6}
    F = P27.r25_closures(ns, names=tuple(P27.R25_FUNCS) + ("surface_whole",))
    one, firsts, enc_ids, span_pos, split_shared = (F[k] for k in ("one", "firsts", "enc_ids", "span_pos", "split_shared"))
    run_rows, row_tensors, read0 = F["run_rows"], F["row_tensors"], F["read0"]
    ns30 = {"torch": torch, "lm": lm, "tok": tok, "sig6": sig6, "coords2": P30.coords2, "INFO": INFO, "R20": R20, "code_prod": code_prod, "FMTS": P35.FMTS}
    G30 = P35.nested_closures(P30.__file__, "_run30", R30_FUNCS, ns30)
    clean_coords, px_fn, logged = (G30[k] for k in R30_FUNCS)
    c_fallback = []

    def oneC(w: str, iid: str, k: str) -> int:
        t_ = one_or_none(tok, w)
        if t_ is None:
            c_fallback.append([iid, k, w])
            return first_tok(tok, w)
        return t_

    empty_first = []
    # >>> Run 43's / Run 45's item block (run35_probe.py lines 238-260), with one() of C, C' -> oneC (B, B' are single tokens: usable_split)
    #     and the empty first-token raise -> a recorded skip
    for it in list(items):
        n_ = len(INFO)
        desc = it["desc"]
        bfirst, bpfirst = split_shared(firsts([it["bridge"]] + list(it["bridge_accept"])), firsts([it["bp"]] + list(it["bp_accept"])))
        cp_it = by_bridge.get(it["nb_cp"])
        cpw = [it["nb_cp"]] + (list(cp_it["bridge_accept"]) if cp_it else [])
        cpfirst = [t for t in firsts(cpw) if t not in set(bfirst) | set(bpfirst)]
        sB, sBp = first_words(R20, [it["bridge"]] + list(it["bridge_accept"])), first_words(R20, [it["bp"]] + list(it["bp_accept"]))
        info = {"id": it["id"], "group": it["group"], "category": it["category"], "bridge": it["bridge"], "bp": it["bp"], "C": it["nb_c"],
                "Cp": it["nb_cp"], "tB": one(it["bridge"]), "tBp": one(it["bp"]), "tC": oneC(it["nb_c"], it["id"], "nb_c"),
                "tCp": oneC(it["nb_cp"], it["id"], "nb_cp"), "bfirst": bfirst,
                "bpfirst": bpfirst, "cpfirst": cpfirst, "sets_br": {"fBp": set(), "fB": set(), "Bp": sBp, "B": sB}, "rel": [], "cp_item": cp_it["id"] if cp_it else None}
        if not (bfirst and bpfirst):
            empty_first.append([it["id"], "empty bridge first-token set"])
            items.remove(it)
            continue
        crel = {r_["rel"]: r_ for r_ in (cp_it or {}).get("relations", [])}
        for rel in it["relations"]:
            g_, p_ = split_shared(firsts([rel["answer"]] + list(rel["accept"])), firsts([rel["fbp"]] + list(rel["fbp_accept"])))
            cr = crel.get(rel["rel"])
            fcw = [rel["fc"]] + ([cr["answer"]] + list(cr["accept"]) if cr else [])
            c_ = [t for t in firsts(fcw) if t not in set(g_) | set(p_)]
            info["rel"].append({"gfirst": g_, "pfirst": p_, "cfirst": c_, "fc_words": sorted(first_words(R20, fcw)),
                                "sets": {"fBp": first_words(R20, [rel["fbp"]] + list(rel["fbp_accept"])), "fB": first_words(R20, [rel["answer"]] + list(rel["accept"])),
                                         "Bp": sBp, "B": sB}})
    # <<<
        info["rows"] = {}
        info["rows43"] = {}
        INFO.append(info)
    unusable.extend(empty_first)
    ids = [it["id"] for it in items]
    result["c_fallback"] = c_fallback
    result["usable"] = ids
    result["n_usable"] = len(ids)

    def single_ids(forms) -> list:
        """the token ids of the forms that are one token each (no special tokens); Run 38's (as in run43_probe.py)"""
        out_ = []
        for s_ in forms:
            t_ = tok(s_, add_special_tokens=False).input_ids
            if len(t_) == 1 and int(t_[0]) not in out_:
                out_.append(int(t_[0]))
        return out_

    YES, NO = single_ids(["yes", "Yes", " yes", " Yes"]), single_ids(["no", "No", " no", " No"])
    result["token_ids"] = {"yes": {str(t): tok.decode([t]) for t in YES}, "no": {str(t): tok.decode([t]) for t in NO},
                           "A": {str(t): tok.decode([t]) for t in AB["A"]}, "B": {str(t): tok.decode([t]) for t in AB["B"]}, "letters": {}}
    ns43 = {"torch": torch, "dev": dev, "lm": lm, "tok": tok, "ROWS": ROWS, "INFO": INFO, "enc_ids": enc_ids, "span_pos": span_pos, "YES": YES, "NO": NO,
            "read0": read0, "code_prod": code_prod, "R20": R20, "code_let": P43.code_let, "code_yn": P43.code_yn}
    G43 = P35.nested_closures(P43.__file__, "_run43", R43_FUNCS, ns43)
    add43, read43, rec43, pos_mask43 = (G43[k] for k in R43_FUNCS)

    # ---------------------------------------------------------------- rows (Run 45's, LETYN / IDYN left out, the lettered choice added)
    C1, ANK, GATE, SKIPS = [], {}, [], {}
    for n_, it in enumerate(items):
        info = INFO[n_]
        cat = it["category"]
        SKIPS[it["id"]] = []
        for j, prop in enumerate(P45.BANK[cat]):
            if P45.skip_prop(it["desc"], prop):
                SKIPS[it["id"]].append(j)
                continue
            for pt in ("D", "N", "Np"):
                u, fo, fl = P45.build45("prop", it, P43.YN43, prop, pt)
                C1.append(add43(n_, f"C{j}", "fyn45", u, fo, fl, [], pt))
        lets = [str(it["bridge"]).strip()[:1].upper(), str(it["bp"]).strip()[:1].upper()]
        info["letters"] = lets
        info["let_ids"] = [single_ids([x_, " " + x_]) for x_ in lets] if lets[0] != lets[1] else [[], []]
        result["token_ids"]["letters"][it["id"]] = {x_: {str(t): tok.decode([t]) for t in single_ids([x_, " " + x_])} for x_ in lets}
        desc, nm_b, nm_bp = it["desc"], it["bridge"], it["bp"]
        fills = {"D": desc, "N": nm_b, "Np": nm_bp}
        ank = []
        for pt in ("D", "N", "Np"):
            u, fo, cs = P43.build_user("prod", it, fills[pt], 0)
            k_ = add43(n_, "prod1", "fprod", u, fo, fills[pt], cs, pt, rel=0)
            (GATE if pt == "Np" else ank).append(k_)
        u, fo, cs = P43.build_user("br", it, desc)
        ank.append(add43(n_, "br", "fbr", u, fo, desc, cs, "D"))
        u, fo, cs = P43.build_user("let", it, desc)
        ank.append(add43(n_, "let", "flet", u, fo, desc, cs, "D"))
        for o in (0, 1):
            u, fo, cs = P43.build_user("yn", it, desc, 0, o)
            ank.append(add43(n_, f"yn{o}", "fyn", u, fo, desc, cs, "D", rel=0, order=o))
        for o in (0, 1):
            u, fo, cs = P43.build_user("ch", it, desc, 0, o)
            ank.append(add43(n_, f"ch{o}", "fch", u, fo, desc, cs, "D", rel=0, order=o))
        ANK[n_] = ank

    for r in ROWS:
        r["fill_str"] = tok.decode(r["ids"][r["desc"][0]: r["desc"][-1] + 1]).strip()
    result.update({"ids": ids, "n": len(items), "groups": {inf["id"]: [inf["group"], inf["category"]] for inf in INFO}, "skips": SKIPS,
                   "rows47": {str(r["key"]): {"item": INFO[r["item"]]["id"], "name": r["name"], "ptype": r["ptype"], "kind": r["kind"], "order": r["order"],
                                              "n_ids": len(r["ids"]), "fill0": r["fill0"], "fill0_tok": tok.decode([r["ids"][r["fill0"]]]),
                                              "fill_last": r["desc"][-1], "n_fill": len(r["desc"]),
                                              "cand_pos": r["cand_pos"], "cand_tok": [tok.decode([r["ids"][p]]) for p in r["cand_pos"]],
                                              "fill_str": r["fill_str"], "text": r["text"]}
                              for r in ROWS}})
    log(f"loaded {model_key} lens {lens_rev} in {t_load:.0f}s; lens layers {lens_layers[0]}-{lens_layers[-1]} ({len(lens_layers)}); bands "
        f"{ {k: [v[0], v[-1]] for k, v in BANDS.items()} } missing {band_missing}; usable {len(items)} of {len(ids0)} (unusable {unusable}); "
        f"clean1 rows {len(C1)}, anchor rows {sum(len(v) for v in ANK.values())}, gate rows {len(GATE)}; steps {steps}")
    save()
    if cfg.get("rows_only"):
        result["done"] = True
        save()
        return json.loads(json.dumps(result, default=lambda o: o.item() if hasattr(o, "item") else (o.tolist() if hasattr(o, "tolist") else str(o))))

    # ---------------------------------------------------------------- tables
    t0 = time.time()
    uid = sorted({INFO[n_][k] for n_ in range(len(INFO)) for k in ("tB", "tBp", "tC", "tCp")})
    UPOS.update({t: j for j, t in enumerate(uid)})
    uid_t = torch.as_tensor(uid, device=dev)
    VPX = {l: ops.atoms(l, uid_t, unit=False).float().contiguous() for l in ALL_L}
    result["seconds"]["tables"] = time.time() - t0
    save()

    FGEN = {k_: (P25.F_MAX_NEW, lambda txt, r: R20.state_done(txt, 1)) for k_ in ("fbr", "fprod")}
    FGEN.update({k_: (P43.GEN43, lambda txt, r: any(c_.isalpha() for c_ in txt)) for k_ in ("flet", "fyn")})

    def read47(r: dict, lg) -> dict:
        if r["kind"] == "fyn45":
            return read43(dict(r, kind="fyn"), lg)
        return read43(r, lg)

    def rr(keys, edit_fn=None):
        return run_rows(keys, edit_fn, gen=FGEN, deadline=t_hard, reader=read47)

    def rec47(o: dict, n_: int) -> dict:
        rec = rec43(o, n_)
        for nm_, k in INFO[n_]["rows43"].items():
            if ROWS[k]["kind"] == "fyn45" and k in o:
                rec[nm_] = [o[k]["z"], o[k]["mass"]]
        return rec

    def ident_wrap(f, l, rows_, b, idx, CCl, chk):
        """IX|WS, step 0: Run 43's px_fn with Run 43's pos_mask43 and the clean coordinates; logs the largest output difference (Run 45's)"""
        ref = px_fn(l, pos_mask43(rows_, b), idx, rows_, CCl, None, VPX)

        def f2(resid):
            out = f(resid)
            o2 = ref(resid)
            if out.shape == o2.shape:
                chk["max_abs_diff"] = max(chk.get("max_abs_diff", 0.0), float((out.float() - o2.float()).abs().max()))
                chk["n_calls"] = chk.get("n_calls", 0) + 1
            else:
                chk["shape_mismatch"] = chk.get("shape_mismatch", 0) + 1
            return out

        return f2

    def arm_builder(a: float, layers, diag: dict, eff: dict, n1: dict, chk=None):
        def build(rows_, b, step):
            mk = pos_mask43(rows_, b)
            if step == 1:
                for j, r in enumerate(rows_):
                    n1[str(r["key"])] = [int(mk[j].sum()), int(b.lengths[j])]
            dg = diag if step == 0 else None
            idx = row_tensors(rows_)
            CC = clean_coords(b, idx, layers, VPX)
            eds = [(l, px_fn(l, mk, idx, rows_, P45.strength_cc(CC[l], a), dg, VPX)) for l in layers]
            if step == 0:
                if chk is not None:
                    eds = [(l, ident_wrap(f, l, rows_, b, idx, CC[l], chk)) for l, f in eds]
                eds = [(l, logged(f, l, rows_, mk, eff)) for l, f in eds]
            return eds

        return build

    S2: list = []

    def run_clean1() -> None:
        t0 = time.time()
        o = rr(C1)
        tab, units = {}, {}
        for n_, it in enumerate(items):
            rec = rec47(o, n_)
            cat = it["category"]
            props = {}
            for j in range(len(P45.BANK[cat])):
                if all(f"C{j}|{pt}" in rec for pt in ("D", "N", "Np")):
                    props[j] = {pt: tuple(rec[f"C{j}|{pt}"]) for pt in ("D", "N", "Np")}
            sel = P45.select_units(props, list(range(len(P45.BANK[cat]))))
            u = {k: sel[k] for k in ("yn", "ny", "ay", "an")}
            u["class"] = {str(j): c for j, c in sel["class"].items()}
            units[it["id"]] = u
            tab[it["id"]] = {"props": {str(j): {pt: list(v) for pt, v in p.items()} for j, p in props.items()}}
            R_ = INFO[n_]["rows43"]
            for j in sorted({u[k] for k in ("yn", "ny", "ay", "an") if u[k] is not None}):
                S2.extend([R_[f"C{j}|D"], R_[f"C{j}|N"]])
            S2.extend(ANK[n_])
        result["clean1"] = tab
        result["units"] = units
        result["s2_rows"] = len(S2)
        cnt = {k: sum(units[i][k] is not None for i in units) for k in ("yn", "ny", "ay", "an")}
        result["unit_counts"] = cnt
        result["seconds"]["clean1"] = time.time() - t0
        result["mem_gb"]["clean1"] = mem()
        log(f"clean1 ({time.time() - t0:.0f}s): {len(C1)} rows; units {cnt}; stage-2 rows {len(S2)}; peak GPU {mem()} GB")
        save()

    def run_clean2() -> None:
        t0 = time.time()
        o = rr(S2)
        o.update(rr(GATE))
        result["clean2"] = {INFO[n_]["id"]: rec47(o, n_) for n_ in range(len(INFO))}
        if any(o[k].get("stop") == "t_hard" for k in S2 + GATE if "stop" in o[k]):
            result["skipped"].append(["clean2", "generation steps after t_hard"])
        result["seconds"]["clean2"] = time.time() - t0
        result["mem_gb"]["clean2"] = mem()
        log(f"clean2 ({time.time() - t0:.0f}s): {len(S2) + len(GATE)} rows; peak GPU {mem()} GB")
        save()

    def run_arm(name: str) -> None:
        a, pset, band = ARMS[name]
        layers = BANDS[band]
        t0 = time.time()
        diag, eff, n1 = {}, {}, {}
        chk = {} if name == "IX|WS" else None
        o = rr(S2, arm_builder(a, layers, diag, eff, n1, chk))
        result["conds"][name] = {INFO[n_]["id"]: rec47(o, n_) for n_ in range(len(INFO))}
        per_row, lay = {}, {}
        for k, v in eff.items():
            ns_ = sorted({x[0] for x in v.values()})
            rrs = [x[1] for x in v.values()]
            ce = max([diag.get(k, {}).get(l, [0] * 7)[6] for l in v] or [0.0])
            per_row[k] = {"n": ns_[0] if len(ns_) == 1 else ns_, "rr": sig6(float(np.mean(rrs))), "ce": ce}
            for l, x in v.items():
                lay.setdefault(l, []).append(x[1])
        result["eff"][name] = per_row
        result["eff_layer"][name] = {l: sig6(float(np.mean(x))) for l, x in sorted(lay.items(), key=lambda t: int(t[0]))}
        result["n1"][name] = n1
        result["clamp_err_max"][name] = max([x[l][6] for x in diag.values() for l in x] or [0.0])
        cel: dict = {}
        for x in diag.values():
            for l, v in x.items():
                cel[l] = max(cel.get(l, 0.0), v[6])
        result["clamp_err_layer"][name] = cel
        if chk is not None:
            result["checks"]["a1_identity"] = chk
        if any(o[k].get("stop") == "t_hard" for k in S2 if "stop" in o[k]):
            result["skipped"].append([name, "generation steps after t_hard"])
        result["seconds"].setdefault("conds", {})[name] = time.time() - t0
        result["mem_gb"][name] = mem()
        log(f"{name}: band {layers[0]}-{layers[-1]}; clamp err max {result['clamp_err_max'][name]:.2e}; identity {chk}; {time.time() - t0:.0f}s; peak GPU {mem()} GB")
        save()

    slowest = 0.0
    for st in steps:
        el = time.time() - t_start
        if el > t_max:
            result["skipped"].append([st, "t_max"])
            continue
        if st not in ("clean1", "clean2") and el + 1.15 * slowest > t_hard:
            result["skipped"].append([st, f"would end after t_hard (slowest step {slowest:.0f}s)"])
            continue
        if st != "clean1" and not result["units"]:
            result["skipped"].append([st, "no clean1 pass"])
            continue
        t0 = time.time()
        try:
            if st == "clean1":
                run_clean1()
            elif st == "clean2":
                run_clean2()
            else:
                run_arm(st)
        except Exception as e:  # noqa: BLE001
            import traceback

            result.setdefault("errors", {})[st] = traceback.format_exc()[-3000:]
            log(f"{st}: ERROR {type(e).__name__}: {str(e)[:300]}")
            if cuda:
                torch.cuda.empty_cache()
            save()
        if st not in ("clean1",):
            slowest = max(slowest, time.time() - t0)
    if result["skipped"]:
        log(f"skipped {len(result['skipped'])}: {result['skipped'][:8]}")
    result["done"] = True
    save()
    log(f"saved {out_path}, wall {result['wall_s'] / 60:.1f} min, usd est {result['usd_est']:.2f}")
    return json.loads(json.dumps(result, default=lambda o: o.item() if hasattr(o, "item") else (o.tolist() if hasattr(o, "tolist") else str(o))))


# ======================================================================================================= Modal app (Run 45's image + run45_probe.py)
if modal is not None:
    app = modal.App(os.environ.get("LW600_APP47", APP))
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
        .add_local_file(str(_HERE.parent / "run35_probe.py"), f"{CODE}/run35_probe.py")
        .add_local_file(str(_HERE.parent / "run43_probe.py"), f"{CODE}/run43_probe.py")
        .add_local_file(str(_HERE.parent / "run45_probe.py"), f"{CODE}/run45_probe.py")
        .add_local_file(str(WS / ITEMS_F_REL), PATHS["items_f"])
    )
    SECRETS = [modal.Secret.from_name("huggingface-secret")]

    @app.function(image=_img, gpu="H100", volumes={"/cache": hf_vol, "/results": res_vol}, secrets=SECRETS,
                  timeout=MODAL_TIMEOUT_S, startup_timeout=STARTUP_TIMEOUT_S, memory=98304, cpu=8, scaledown_window=2)
    def run47(model_key: str, stage: str, cfg_json: str = "{}") -> dict:
        """Run 47: Run 45's clamped exchange on Gemma-3-27B-it (IX|WS, IX|EARLY, IX|LATE, IX2|WS), PROP and Run 43's readers"""
        return _run47(model_key, stage, json.loads(cfg_json or "{}"), hf_vol, res_vol)
