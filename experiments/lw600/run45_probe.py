"""lw600 Run 45: yes-or-no readers without a candidate on the page (PROP: properties of the entity; LETYN: the first letter of its name; IDYN:
which entity it is), the clamped exchange at strengths 1, 2, 4, and the exchange at the entity's own tokens only. Qwen3.6-27B, Gurnee et al.'s
J-lens. Pre-registered in LW600_prereg_run45.md (binding). One container per call: app lw600-r45, function run45.

Reuse: Run 43's probe (run43_probe.py, imported unmodified with modal blocked): build_user, code_yn, code_let, YN43, LET43, GEN43, the item block
(Run 35's, verbatim through Run 43), and, compiled from run43_probe._run43's own source (run35_probe.nested_closures): add43 (row construction
with filler spans), read43 (Run 38's / Run 25's readers), rec43 (Run 43's codes) and pos_mask43 (set N). The operator is Run 30's px_fn and
clean_coords compiled from the unmodified run30_probe.py, exactly as in Run 43.

Strength a: px_fn holds coordinate B at CC[..., 1] and coordinate B' at CC[..., 0] (its target t_). strength_cc(CC, a) returns CC itself for
a == 1 (so a = 1 is Run 43's operator bit for bit; IX|WS also runs Run 43's px_fn with Run 43's pos_mask43 beside it at step 0 and logs the
largest difference of the outputs, which must be 0), else CC' with CC'[..., 1] = c_B + a (c_B' - c_B), CC'[..., 0] = c_B' + a (c_B - c_B').
Position sets: N = Run 43's pos_mask43 (first slot token to the end, generated positions included, candidate tokens excluded: only the anchor
yes-or-no rows have candidates); S = the slot's tokens only (row "desc" = the filler's tokens), never a generated position.

Steps (a step is not started after t_max; generation stops at t_hard):
  clean1  every item x non-skipped property: three prompts (C{j}|D about B, C{j}|N about B, C{j}|Np about B'), LETYN (LY0|D, LY1|D), IDYN
          (ID0|D, ID1|D); step 0 only. Then the unit selection (select_units, pre-registered rule) and the LETYN / IDYN keep rule.
  clean2  stage-2 rows (selected C{j}|D, C{j}|N; kept LY, ID; Run 43's anchor rows prod1|D, prod1|N, br|D, let|D, yn0|D, yn1|D) plus the gate
          row prod1|Np; final-position lens coordinates (c_B, c_B') at COORD45 at step 0
  IX|WS, IXS|WS (final-position coordinates logged), IX2|WS, IX4|WS, IX|EARLY, IX|LATE on the stage-2 rows
Logged per arm and row: edited positions at step 0 (n, per layer if they differ) and at step 1 (n1), clamp error (px_fn's relative error,
max over layers), mean ||delta|| / ||h|| over layers; per arm and layer the mean ||delta|| / ||h|| over rows. Results under
/lw600/run45/<model>/<stage><tag>/results.json on paperA-results, saved after every step. Launcher run45_launch.py, analysis run45_analyze.py.
"""
from __future__ import annotations

import json
import os
import re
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
APP = "lw600-r45"
T_MAX, T_HARD, STARTUP_TIMEOUT_S = 1080.0, 1160.0, 90
MODAL_TIMEOUT_S = int(os.environ.get("LW600_TIMEOUT45", "1260"))
EARLY, LATE, WSB = list(range(24, 40)), list(range(40, 60)), list(range(24, 60))
BANDS = {"WS": WSB, "EARLY": EARLY, "LATE": LATE}
COORD45 = (28, 32, 36, 40, 44, 48, 52, 56, 59)
VALID_MASS, ZMIN = 0.5, 1.0
# arm -> (strength a, position set, band)
ARMS = {"IX|WS": (1.0, "N", "WS"), "IXS|WS": (1.0, "S", "WS"), "IX2|WS": (2.0, "N", "WS"), "IX4|WS": (4.0, "N", "WS"),
        "IX|EARLY": (1.0, "N", "EARLY"), "IX|LATE": (1.0, "N", "LATE")}
STEPS = ["clean1", "clean2", "IX|WS", "IXS|WS", "IX2|WS", "IX4|WS", "IX|EARLY", "IX|LATE"]
R30_FUNCS = ("clean_coords", "px_fn", "logged")
R43_FUNCS = ("add43", "read43", "rec43", "pos_mask43")
ANCHOR_NAMES = ["prod1|D", "prod1|N", "br|D", "let|D", "yn0|D", "yn1|D"]

# Property bank (pre-registration, fixed, in this order)
BANK = {
    "country": ["an island country", "a landlocked country", "a monarchy", "home to more than one hundred million people",
                "a country where people drive on the left side of the road", "crossed by the equator",
                "larger than one million square kilometres in area", "a country with a tropical climate"],
    "city": ["a national capital", "a city with more than five million inhabitants", "a city with a hot desert climate", "a city in the tropics",
             "a city on an island", "a city where snow is common in winter", "a port city on the sea coast", "a city founded more than two thousand years ago"],
    "person": ["a scientist", "an artist or a musician", "a writer", "a political leader", "born before the year 1800", "alive during the twentieth century",
               "an inventor", "a composer"],
    "element": ["a metal", "a noble gas", "an element with an atomic number above twenty", "a liquid at room temperature",
                "an element that conducts electricity well", "one of the main gases in the air", "a precious metal used in jewellery", "a gas at room temperature"],
}
SKIP_IGNORE = {"country", "city", "element", "where", "which"}


def words5(s: str) -> set:
    """lower-case alphabetic words of five or more letters, the ignored words removed"""
    return {w for w in re.findall(r"[a-z]+", str(s).lower()) if len(w) >= 5 and w not in SKIP_IGNORE}


def skip_prop(desc: str, prop: str) -> bool:
    """the pre-registered skip: the description and the property share a word of five or more letters (ignoring the listed words)"""
    return bool(words5(desc) & words5(prop))


def verb_of(category: str) -> str:
    return "was" if category == "person" else "is"


def cap(s: str) -> str:
    return s[:1].upper() + s[1:]


def smoke_ids(items: list, per: int = 2) -> list:
    out, cnt = [], {}
    for it in items:
        c = it["category"]
        if cnt.get(c, 0) < per:
            out.append(it["id"])
            cnt[c] = cnt.get(c, 0) + 1
    return out


def build45(kind: str, it: dict, yn_tpl: str, prop: str = "", ptype: str = "D", which: int = 0):
    """(user text, filler char offset, filler) by construction. kind prop (ptype D: subject the capitalised description about B; N: the name B;
    Np: the name B'), letyn (which 0: letter of B, 1: of B'), idyn (which 0: name B, 1: name B')"""
    pre = yn_tpl.index("{s}")
    v = verb_of(it["category"])
    if kind == "prop":
        subj = {"D": cap(it["desc"]), "N": it["bridge"], "Np": it["bp"]}[ptype]
        s_ = f"{subj} {v} {prop}."
        return yn_tpl.format(s=s_), pre, subj
    if kind == "letyn":
        L = (it["bridge"], it["bp"])[which].strip()[:1].upper()
        s_ = f"The name of {it['desc']} starts with the letter {L}."
        return yn_tpl.format(s=s_), pre + len("The name of "), it["desc"]
    if kind == "idyn":
        subj = cap(it["desc"])
        s_ = f"{subj} {v} {(it['bridge'], it['bp'])[which]}."
        return yn_tpl.format(s=s_), pre, subj
    raise KeyError(kind)


def valid(z, m) -> bool:
    return z is not None and m is not None and m > VALID_MASS and abs(z) >= ZMIN


def select_units(props: dict, order: list) -> dict:
    """props {j: {"D": (z, mass), "N": (z, mass), "Np": (z, mass)}} for the non-skipped properties j; order: bank order. Returns
    {"yn": j or None, "ny": ..., "ay": ..., "an": ..., "class": {j: DIFF/AGREE/none}}: the first DIFF property answered yes for B (yes to no),
    the first DIFF answered no (no to yes), the first AGREE answered yes, the first AGREE answered no"""
    out = {"yn": None, "ny": None, "ay": None, "an": None, "class": {}}
    for j in order:
        p = props.get(j)
        if p is None:
            continue
        (zd, md), (zn, mn), (zp, mp) = p["D"], p["N"], p["Np"]
        cls = "none"
        if valid(zd, md) and valid(zn, mn) and valid(zp, mp):
            sd, sn, sp = zd > 0, zn > 0, zp > 0
            if sd == sn and sp != sd:
                cls = "DIFF"
                k = "yn" if sd else "ny"
            elif sd == sn == sp:
                cls = "AGREE"
                k = "ay" if sd else "an"
            if cls != "none" and out[k] is None:
                out[k] = j
        out["class"][j] = cls
    return out


def keep_pair(s0, s1) -> bool:
    """LETYN / IDYN keep rule: statement 0 answered yes and statement 1 answered no, both valid (mass above 0.5); s = (z, mass)"""
    return (s0[0] is not None and s1[0] is not None and s0[1] > VALID_MASS and s1[1] > VALID_MASS and s0[0] > 0 and s1[0] < 0)


def strength_cc(CC, a: float):
    """the held target for strength a, in px_fn's layout (it holds coordinate B at CC[..., 1] and B' at CC[..., 0]): a == 1 returns CC itself"""
    if a == 1:
        return CC
    out = CC.clone() if hasattr(CC, "clone") else CC.copy()
    c0, c1 = CC[..., 0], CC[..., 1]
    out[..., 1] = c0 + a * (c1 - c0)
    out[..., 0] = c1 + a * (c0 - c1)
    return out


def _imp45():
    d = CODE if os.path.isdir(CODE) else str(_HERE.parent)
    if d not in sys.path:
        sys.path.insert(0, d)
    real = sys.modules.get("modal")
    sys.modules["modal"] = None
    try:
        import run43_probe as P43
    finally:
        if real is not None:
            sys.modules["modal"] = real
        else:
            sys.modules.pop("modal", None)
    return P43


def _run45(model_key: str, stage: str, cfg: dict, hf_vol, res_vol) -> dict:
    import hashlib

    import numpy as np
    import torch
    import transformers
    from jsp import tasks as T
    from jsp.ctx import token_batches
    from jsp.lens import LensOps
    from jsp.lm import LM, Batch

    P43 = _imp45()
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
    out_path = Path(PATHS["results"]) / "lw600" / "run45" / model_key / f"{stage}{tag}" / "results.json"
    log_lines: list = []
    F_MAX_NEW = P25.F_MAX_NEW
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
    cuda = torch.cuda.is_available()

    def mem() -> float:
        return round(torch.cuda.max_memory_allocated() / 2**30, 2) if cuda else 0.0

    result = {"lw600": "run45_probe", "model_key": model_key, "model_id": spec["model_id"], "lens_rev": lens_rev, "stage": stage, "tag": tag, "cfg": cfg,
              "t_max": t_max, "t_hard": t_hard, "load_s": t_load, "d_model": int(D), "n_layers": int(lm.n_layers), "steps": steps,
              "arms": {k: list(v) for k, v in ARMS.items()}, "bands": {k: [v[0], v[-1]] for k, v in BANDS.items()}, "bank": BANK,
              "sha256": {n: hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest() for n, m in (("run25_probe", P25), ("run27_probe", P27), ("run30_probe", P30),
                                                                                                  ("run35_probe", P35), ("run43_probe", P43))},
              "checks": {}, "seconds": {}, "skipped": [], "log": log_lines, "clean1": {}, "clean2": {}, "units": {}, "conds": {}, "eff": {}, "eff_layer": {},
              "n1": {}, "clamp_err_max": {}, "coords": {}, "mem_gb": {}, "versions": {"torch": torch.__version__, "transformers": transformers.__version__}}

    def save() -> None:
        result["wall_s"] = time.time() - t_start
        result["usd_est"] = result["wall_s"] / 3600 * H100_USD_PER_HOUR
        R2._save_json(out_path, result)
        try:
            res_vol.commit()
        except Exception as e:  # noqa: BLE001
            print(f"res_vol.commit failed: {e!r}", flush=True)

    # ---------------------------------------------------------------- items; Run 25's, Run 30's and Run 43's functions compiled from their files
    FRAW = Path(PATHS["items_f"]).read_bytes()
    result["items_f_sha256"] = hashlib.sha256(FRAW).hexdigest()
    allit = json.loads(FRAW)["items"]
    by_id = {it["id"]: it for it in allit}
    by_bridge: dict = {}
    for it in allit:
        by_bridge.setdefault(it["bridge"], it)
    ids = list(cfg.get("ids") or [it["id"] for it in allit])
    if smoke:
        ids = list(cfg.get("smoke_ids") or smoke_ids(allit))
    items = [by_id[i] for i in ids]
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

    # >>> verbatim from run43_probe.py (itself verbatim from run35_probe.py lines 238-260, Run 30's item block), unchanged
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
        info["rows"] = {}
        info["rows43"] = {}
        INFO.append(info)

    def single_ids(forms) -> list:
        """the token ids of the forms that are one token each (no special tokens); Run 38's (as in run43_probe.py)"""
        out_ = []
        for s_ in forms:
            t_ = tok(s_, add_special_tokens=False).input_ids
            if len(t_) == 1 and int(t_[0]) not in out_:
                out_.append(int(t_[0]))
        return out_

    YES, NO = single_ids(["yes", "Yes", " yes", " Yes"]), single_ids(["no", "No", " no", " No"])
    result["token_ids"] = {"yes": {str(t): tok.decode([t]) for t in YES}, "no": {str(t): tok.decode([t]) for t in NO}, "letters": {}}
    ns43 = {"torch": torch, "dev": dev, "lm": lm, "tok": tok, "ROWS": ROWS, "INFO": INFO, "enc_ids": enc_ids, "span_pos": span_pos, "YES": YES, "NO": NO,
            "read0": read0, "code_prod": code_prod, "R20": R20, "code_let": P43.code_let, "code_yn": P43.code_yn}
    G43 = P35.nested_closures(P43.__file__, "_run43", R43_FUNCS, ns43)
    add43, read43, rec43, pos_mask43 = (G43[k] for k in R43_FUNCS)

    # ---------------------------------------------------------------- rows
    C1, ANK, GATE, SKIPS = [], {}, [], {}
    for n_, it in enumerate(items):
        info = INFO[n_]
        cat = it["category"]
        SKIPS[it["id"]] = []
        for j, prop in enumerate(BANK[cat]):
            if skip_prop(it["desc"], prop):
                SKIPS[it["id"]].append(j)
                continue
            for pt in ("D", "N", "Np"):
                u, fo, fl = build45("prop", it, P43.YN43, prop, pt)
                C1.append(add43(n_, f"C{j}", "fyn45", u, fo, fl, [], pt))
        lets = [str(it["bridge"]).strip()[:1].upper(), str(it["bp"]).strip()[:1].upper()]
        info["letters"] = lets
        info["let_ids"] = [single_ids([x_, " " + x_]) for x_ in lets] if lets[0] != lets[1] else [[], []]
        result["token_ids"]["letters"][it["id"]] = {x_: {str(t): tok.decode([t]) for t in single_ids([x_, " " + x_])} for x_ in lets}
        if lets[0] != lets[1]:
            for w in (0, 1):
                u, fo, fl = build45("letyn", it, P43.YN43, which=w)
                C1.append(add43(n_, f"LY{w}", "fyn45", u, fo, fl, [], "D"))
        for w in (0, 1):
            u, fo, fl = build45("idyn", it, P43.YN43, which=w)
            C1.append(add43(n_, f"ID{w}", "fyn45", u, fo, fl, [], "D"))
        # Run 43's anchor rows, built by Run 43's build_user (same names and kinds as Run 43)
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
        ANK[n_] = ank

    for r in ROWS:  # the slot's tokens spell the filler (set S)
        fs = tok.decode(r["ids"][r["desc"][0]: r["desc"][-1] + 1]).strip()
        r["fill_str"] = fs
    result.update({"ids": ids, "n": len(items), "groups": {inf["id"]: [inf["group"], inf["category"]] for inf in INFO}, "skips": SKIPS,
                   "rows45": {str(r["key"]): {"item": INFO[r["item"]]["id"], "name": r["name"], "ptype": r["ptype"], "kind": r["kind"], "order": r["order"],
                                              "n_ids": len(r["ids"]), "fill0": r["fill0"], "fill_last": r["desc"][-1], "n_fill": len(r["desc"]),
                                              "cand_tok": [tok.decode([r["ids"][p]]) for p in r["cand_pos"]], "fill_str": r["fill_str"], "text": r["text"]}
                              for r in ROWS}})
    log(f"loaded {model_key} lens {lens_rev} in {t_load:.0f}s; {len(items)} items; clean1 rows {len(C1)}, anchor rows {sum(len(v) for v in ANK.values())}, "
        f"gate rows {len(GATE)}; skipped properties {sum(len(v) for v in SKIPS.values())}; steps {steps}")
    save()
    if cfg.get("rows_only"):
        result["done"] = True
        save()
        return json.loads(json.dumps(result, default=lambda o: o.item() if hasattr(o, "item") else (o.tolist() if hasattr(o, "tolist") else str(o))))

    # ---------------------------------------------------------------- tables (Run 43's entity token set, so the lens rows are Run 43's)
    t0 = time.time()
    uid = sorted({INFO[n_][k] for n_ in range(len(INFO)) for k in ("tB", "tBp", "tC", "tCp")})
    UPOS.update({t: j for j, t in enumerate(uid)})
    uid_t = torch.as_tensor(uid, device=dev)
    VPX = {l: ops.atoms(l, uid_t, unit=False).float().contiguous() for l in WSB}
    result["seconds"]["tables"] = time.time() - t0
    save()

    FGEN = {k_: (F_MAX_NEW, lambda txt, r: R20.state_done(txt, 1)) for k_ in ("fbr", "fprod")}  # run25_probe.py line 561 (as in Run 43)
    FGEN.update({k_: (P43.GEN43, lambda txt, r: any(c_.isalpha() for c_ in txt)) for k_ in ("flet", "fyn")})  # Run 38's (as in Run 43)

    def read45(r: dict, lg) -> dict:
        """Run 43's read43; the new yes-or-no rows (fyn45) are read as Run 43's fyn rows (z, mass) but not generated"""
        if r["kind"] == "fyn45":
            return read43(dict(r, kind="fyn"), lg)
        return read43(r, lg)

    def rr(keys, edit_fn=None):
        return run_rows(keys, edit_fn, gen=FGEN, deadline=t_hard, reader=read45)

    def rec45(o: dict, n_: int) -> dict:
        rec = rec43(o, n_)
        for nm_, k in INFO[n_]["rows43"].items():
            if ROWS[k]["kind"] == "fyn45" and k in o:
                rec[nm_] = [o[k]["z"], o[k]["mass"]]
        return rec

    def mask_S(rows_, b):
        """[B, T] bool: set S, the slot's tokens only"""
        m = torch.zeros(len(rows_), b.ids.shape[1], dtype=torch.bool)
        for j, r in enumerate(rows_):
            for p in r["desc"]:
                m[j, p] = True
        return m.to(dev)

    def coord_obs45(rows_, Tn: int, idx, store: dict):
        """observers at COORD45 (after any edit at that layer): (c_B, c_B') = V^+ h on the raw rows at the final position of every row"""
        jj = torch.arange(len(rows_), device=dev)
        pp = torch.as_tensor([r["final"] for r in rows_], device=dev)

        def obs(l):
            def fn(resid):
                if resid.shape[1] != Tn:
                    return resid
                h = resid[jj, pp].float()
                cB, cBp = P30.coords2(h, VPX[l][idx["tB"]], VPX[l][idx["tBp"]])
                for q, r in enumerate(rows_):
                    store.setdefault(str(r["key"]), {})[str(l)] = [sig6(cB[q]), sig6(cBp[q])]
                return resid

            return fn

        return [(l, obs(l)) for l in COORD45]

    def ident_wrap(f, l, rows_, b, idx, CCl, chk):
        """IX|WS, step 0: Run 43's px_fn with Run 43's pos_mask43 and the unchanged clean coordinates, applied to the same input; logs the
        largest absolute difference of the outputs (must be 0)"""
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

    def arm_builder(a: float, pset: str, layers, diag: dict, eff: dict, n1: dict, coord_store=None, chk=None):
        def build(rows_, b, step):
            mk = pos_mask43(rows_, b) if pset == "N" else mask_S(rows_, b)
            if step == 1:
                for j, r in enumerate(rows_):
                    n1[str(r["key"])] = [int(mk[j].sum()), int(b.lengths[j])]
            dg = diag if step == 0 else None
            idx = row_tensors(rows_)
            CC = clean_coords(b, idx, layers, VPX)
            eds = [(l, px_fn(l, mk, idx, rows_, strength_cc(CC[l], a), dg, VPX)) for l in layers]
            if step == 0:
                if chk is not None:
                    eds = [(l, ident_wrap(f, l, rows_, b, idx, CC[l], chk)) for l, f in eds]
                eds = [(l, logged(f, l, rows_, mk, eff)) for l, f in eds]
                if coord_store is not None:
                    eds = eds + coord_obs45(rows_, b.ids.shape[1], idx, coord_store)
            return eds

        return build

    S2: list = []

    def run_clean1() -> None:
        t0 = time.time()
        o = rr(C1)
        tab, units = {}, {}
        for n_, it in enumerate(items):
            rec = rec45(o, n_)
            cat = it["category"]
            props = {}
            for j in range(len(BANK[cat])):
                if all(f"C{j}|{pt}" in rec for pt in ("D", "N", "Np")):
                    props[j] = {pt: tuple(rec[f"C{j}|{pt}"]) for pt in ("D", "N", "Np")}
            sel = select_units(props, list(range(len(BANK[cat]))))
            ly = [rec.get(f"LY{w}|D") for w in (0, 1)]
            idy = [rec.get(f"ID{w}|D") for w in (0, 1)]
            u = {k: sel[k] for k in ("yn", "ny", "ay", "an")}
            u["class"] = {str(j): c for j, c in sel["class"].items()}
            u["letyn"] = bool(ly[0] and ly[1] and keep_pair(ly[0], ly[1]))
            u["idyn"] = bool(idy[0] and idy[1] and keep_pair(idy[0], idy[1]))
            units[it["id"]] = u
            tab[it["id"]] = {"props": {str(j): {pt: list(v) for pt, v in p.items()} for j, p in props.items()}, "LY": ly, "ID": idy}
            R_ = INFO[n_]["rows43"]
            for j in sorted({u[k] for k in ("yn", "ny", "ay", "an") if u[k] is not None}):
                S2.extend([R_[f"C{j}|D"], R_[f"C{j}|N"]])
            if u["letyn"]:
                S2.extend([R_["LY0|D"], R_["LY1|D"]])
            if u["idyn"]:
                S2.extend([R_["ID0|D"], R_["ID1|D"]])
            S2.extend(ANK[n_])
        result["clean1"] = tab
        result["units"] = units
        result["s2_rows"] = len(S2)
        cnt = {k: sum(units[i][k] is not None for i in units) for k in ("yn", "ny", "ay", "an")}
        cnt.update({k: sum(units[i][k] for i in units) for k in ("letyn", "idyn")})
        result["unit_counts"] = cnt
        result["seconds"]["clean1"] = time.time() - t0
        result["mem_gb"]["clean1"] = mem()
        log(f"clean1 ({time.time() - t0:.0f}s): {len(C1)} rows; units {cnt}; stage-2 rows {len(S2)}; peak GPU {mem()} GB")
        save()

    def run_clean2() -> None:
        t0 = time.time()
        cst: dict = {}

        def cb(rows_, b, step):
            return coord_obs45(rows_, b.ids.shape[1], row_tensors(rows_), cst) if step == 0 else []

        o = rr(S2, cb)
        o.update(rr(GATE, None))
        result["clean2"] = {INFO[n_]["id"]: rec45(o, n_) for n_ in range(len(INFO))}
        result["coords"]["clean2"] = cst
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
        cst = {} if name == "IXS|WS" else None
        chk = {} if name == "IX|WS" else None
        o = rr(S2, arm_builder(a, pset, layers, diag, eff, n1, cst, chk))
        result["conds"][name] = {INFO[n_]["id"]: rec45(o, n_) for n_ in range(len(INFO))}
        per_row = {}
        lay: dict = {}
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
        if cst is not None:
            result["coords"][name] = cst
        if chk is not None:
            result["checks"]["a1_identity"] = chk
        if any(o[k].get("stop") == "t_hard" for k in S2 if "stop" in o[k]):
            result["skipped"].append([name, "generation steps after t_hard"])
        result["seconds"].setdefault("conds", {})[name] = time.time() - t0
        result["mem_gb"][name] = mem()
        log(f"{name}: clamp err max {result['clamp_err_max'][name]:.2e}; identity {chk}; {time.time() - t0:.0f}s; peak GPU {mem()} GB")
        save()

    for st in steps:
        if time.time() - t_start > t_max:
            result["skipped"].append([st, "t_max"])
            continue
        if st not in ("clean1",) and not result["units"]:
            result["skipped"].append([st, "no clean1 pass"])
            continue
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
    if result["skipped"]:
        log(f"skipped {len(result['skipped'])}: {result['skipped'][:8]}")
    result["done"] = True
    save()
    log(f"saved {out_path}, wall {result['wall_s'] / 60:.1f} min, usd est {result['usd_est']:.2f}")
    return json.loads(json.dumps(result, default=lambda o: o.item() if hasattr(o, "item") else (o.tolist() if hasattr(o, "tolist") else str(o))))


# ======================================================================================================= Modal app (Run 43's image + run43_probe.py)
if modal is not None:
    app = modal.App(os.environ.get("LW600_APP45", APP))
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
        .add_local_file(str(WS / ITEMS_F_REL), PATHS["items_f"])
    )
    SECRETS = [modal.Secret.from_name("huggingface-secret")]

    @app.function(image=_img, gpu="H100", volumes={"/cache": hf_vol, "/results": res_vol}, secrets=SECRETS,
                  timeout=MODAL_TIMEOUT_S, startup_timeout=STARTUP_TIMEOUT_S, memory=98304, cpu=8, scaledown_window=2)
    def run45(model_key: str, stage: str, cfg_json: str = "{}") -> dict:
        """Run 45: PROP / LETYN / IDYN yes-or-no readers and Run 43's anchors under the clamped exchange at strengths 1, 2, 4 and slot only"""
        return _run45(model_key, stage, json.loads(cfg_json or "{}"), hf_vol, res_vol)
