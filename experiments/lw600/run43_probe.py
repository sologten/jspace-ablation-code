"""lw600 Run 43: the paper-exact clamped exchange (PX) of the intermediate's two J-lens coordinates on described, named and described-and-named
prompts, three relations, more readers, three bands, with secondary arms. Qwen3.6-27B, Gurnee et al.'s J-lens (neuronpedia qwen-n1000). One
container per call: app lw600-r43, function run43. Pre-registered in LW600_prereg_run43.md (binding; written 21:57:07Z before this file).

Items: the 77 Part F items of data/run24_items_v1.json (cfg ids, default every item in file order; the smoke stage takes cfg smoke_ids).
Item set-up: Run 30's / Run 35's info block (run35_probe.py lines 238-260), verbatim.
Prompt types (the slot {X} of relation r's template q_r is filled with F):
  D   F = the description                          (Run 35's two-step prompt)
  N   F = the entity's name (item "bridge")
  DN  F = "{desc}, {bridge},"
  Np  F = the alternative's name (item "bp"); clean pass only (the gate: the model knows the target)
Readers (chat, lm.chat, Run 25's conventions):
  prod{r}|T  r = 1, 2, 3; T in D, N, DN (and Np, clean only)   STATE_Q.format(q = q_r with {X} -> F)
  ch{o}|T    T in D, N; o = 0, 1                              REC_Q.format(q = q_1 with {X} -> F, x, y); order 0: x = f1(B), y = f1(B')
  yn{o}|T    T in D, N; o = 0 (value f1(B)), 1 (value f1(B'))  YN43.format(s = q_1 with {X} -> F and ___ -> value)
  br|D                                                       BRF_Q.format(desc = desc)  (Run 24's bridge report)
  let|D                                                      LET43.format(desc = desc)  (relation-first first letter)
  Free answers and br: greedy, F_MAX_NEW tokens, Run 20's state_done; let and yn: at most 4 tokens, stop at the first letter (Run 38's);
  ch: step 0 only. Step-0 scores: prod lo (Run 25's read0), ch z (A vs B), yn z (yes vs no, Run 38's one-token forms), let lo (Run 38's).
Positions (set N of Run 35): from the first token of the filler F to the end, generated positions included, except the candidate tokens
  (ch: the listed x and y after the filler; yn: the stated value). The filler and candidate character spans are computed from the prompt's
  construction (not by search) and mapped to tokens with Run 16's span_pos.
Operator: Run 30's PX (run30_probe._run30's clean_coords and px_fn, compiled from the unmodified file): V = [v_B, v_B'] raw lens rows,
  c = V^+ h, h <- h + V (sigma(c_clean) - c), every band layer and decoding step, at the masked positions.
Arms (in this order; a step is not started after t_max):
  clean     every main row and the Np gate rows; coordinate observers at layers 40, 44, ..., 59 (prod rows) at step 0
  IX|WS     PX of B, B' on layers 24-59, every main row
  anchor    Run 35's own rows (Run 30's ten reader prompts, br, entity choice; run35_probe.py 261-291 verbatim) for the Run 35 items
            (run25 E_IDS) and, separately, for the Run 36 Part 1 items (HELD_OUT), in Run 35's batches and with Run 35's / Run 36's own
            lens-row tables, under PX on set N, layers 24-59 (Run 35's PXN|24-59), using this run's mask code
  IX|EARLY  PX of B, B' on 24-39, every main row; observers at layers 40-59 log (c_B, c_B') at the last filler token and the final position
  IX|LATE   PX of B, B' on 40-59, every main row
  AX|WS, AX|EARLY, AX|LATE   PX with V = the lens rows of the asked relation's two answers (single-token forms, see below); prod rows, D and N
  APART|WS  the intermediate's PX edit (WS) projected at each layer on the span of the lens rows of every whole-word one-token form of the
            asked relation's two answers (Run 37's whole_forms of answer, accept, fbp, fbp_accept); applied alone; prod rows, D and N
  AREM|WS   the remainder (edit minus that projection), applied alone; prod rows, D and N
  LL|WS     the logit-lens exchange at equal norm: at each masked position and layer the edit is ||d_PX|| x / ||x||, x = LL(B') - LL(B)
            (Run 25's unit logit-lens atoms), d_PX the PX edit at the same stream; prod rows, D and N
Single-token answer form for AX (and the layer-32 cosine): Run 35's one() (leading-space one-token form) of the answer, then of its accept
  forms; else the leading-space first word; else Run 37's first whole form; none, or both answers the same token: the item-relation is
  left out of AX and recorded (ax_dropped).
Logged per arm at step 0: per row and layer the applied edit (Run 30's logged: positions, mean ||delta||/||h||), PX clamp error, for the
  split arms the answer part's energy share and the largest |cos(remainder, a_i)| and |<remainder, a_i>| / (||h|| ||a_i||) over the forms (the inner-product check), and the largest
  difference between this run's PX edit and Run 30's px_fn edit as applied.
Results under /lw600/run43/<model>/<stage><tag>/results.json on paperA-results, saved after every step. Launcher run43_launch.py, analysis
run43_analyze.py.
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
APP = "lw600-r43"
T_MAX, T_HARD, STARTUP_TIMEOUT_S = 2160.0, 2240.0, 90
MODAL_TIMEOUT_S = int(os.environ.get("LW600_TIMEOUT43", "2340"))
EARLY, LATE, WSB = list(range(24, 40)), list(range(40, 60)), list(range(24, 60))
BANDS = {"WS": WSB, "EARLY": EARLY, "LATE": LATE}
PTYPES = ("D", "N", "DN")
YN43 = "Is this true? {s}\nAnswer yes or no."
LET43 = "The first letter of the name of {desc} is ___.\nFill in the blank. Reply with the letter only."
GEN43 = 4
COORD_L = (40, 44, 48, 52, 56, 59)
COS_L = 32
ARMS = {"IX|WS": ("PX", "WS", "main"), "IX|EARLY": ("PX", "EARLY", "main"), "IX|LATE": ("PX", "LATE", "main"),
        "AX|WS": ("AX", "WS", "ax"), "AX|EARLY": ("AX", "EARLY", "ax"), "AX|LATE": ("AX", "LATE", "ax"),
        "APART|WS": ("SPLIT_A", "WS", "split"), "AREM|WS": ("SPLIT_R", "WS", "split"), "LL|WS": ("LL", "WS", "prodDN")}
STEPS = ["clean", "IX|WS", "anchor", "IX|EARLY", "IX|LATE", "AX|WS", "AX|EARLY", "AX|LATE", "APART|WS", "AREM|WS", "LL|WS"]
R30_FUNCS = ("clean_coords", "px_fn", "logged", "r30_record")
R35_ROW_NAMES = ["prod1|raw", "prod1|chat", "ch0|raw", "ch1|raw", "ch0|chat", "ch1|chat", "pc0|raw", "pc1|raw", "pc0|chat", "pc1|chat"]
SMOKE_IDS = ["pf_country_japan", "pf_city_rome"]  # one Run 35 item (country) and one Run 36 item (city)
# Run 36 Part 1's items, in Run 36's order (run36_probe.HELD_OUT; run43_test.py checks the copy)
R36_IDS = ["pf_country_france", "pf_country_egypt", "pf_country_brazil", "pf_country_germany", "pf_country_portugal", "pf_country_netherlands",
           "pf_country_sweden", "pf_country_thailand", "pf_country_vietnam", "pf_country_poland", "pf_country_austria", "pf_country_hungary",
           "pf_country_finland", "pf_country_chile", "pf_country_colombia", "pf_country_jordan", "pf_country_iceland", "pf_city_rome", "pf_city_paris",
           "pf_element_oxygen", "pf_city_london", "pf_person_shakespeare", "pf_city_berlin", "pf_element_helium", "pf_city_vienna", "pf_element_carbon",
           "pf_city_prague", "pf_city_lisbon", "pf_person_columbus", "pf_city_budapest", "pf_city_warsaw", "pf_city_moscow", "pf_element_silver",
           "pf_person_edison", "pf_city_dublin", "pf_element_neon", "pf_person_lenin", "pf_city_cairo", "pf_person_dickens", "pf_city_baghdad",
           "pf_person_bach", "pf_city_montreal", "pf_city_delhi"]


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
        import run35_probe as P35
    finally:
        if real is not None:
            sys.modules["modal"] = real
        else:
            sys.modules.pop("modal", None)
    return P24, P25, P27, P30, P35


# >>> verbatim from run38b_probe.py (module level), unchanged
def code_let(text: str, letters) -> str:
    """the first letter of the generated text (upper case): B if it is B's name's first letter, Bp if B''s, else other"""
    c = next((ch.upper() for ch in str(text) if ch.isalpha()), "")
    return "B" if c and c == letters[0] else "Bp" if c and c == letters[1] else "other"


def code_yn(text: str) -> str:
    """the first word of the generated text: yes, no or other"""
    w, out = "", []
    for ch in str(text):
        if ch.isalpha():
            w += ch
        elif w:
            break
    w = w.lower()
    return w if w in ("yes", "no") else "other"
# <<< verbatim


def build_user(kind: str, it: dict, F: str, r: int = 0, order: int = 0):
    """(user text, filler char offset in it, [(c0, c1, which)] candidate char spans in it) built by construction; kind prod, ch, yn, br, let"""
    from run25_probe import BRF_Q, REC_Q, STATE_Q

    rel = it["relations"][r]
    q = rel["q"]
    if q.count("{X}") != 1 or q.count("___") != 1:
        raise RuntimeError(f"{it['id']} relation {r + 1}: template {q!r} needs exactly one {{X}} and one ___")
    a, b = q.split("{X}")
    qf = a + F + b
    if kind == "prod":
        user = STATE_Q.format(q=qf)
        return user, user.index(qf) + len(a), []
    if kind == "ch":
        x, y = (rel["answer"], rel["fbp"]) if order == 0 else (rel["fbp"], rel["answer"])
        user = REC_Q.format(q=qf, x=x, y=y)
        x0 = len(qf) + len(" A) ")
        y0 = x0 + len(x) + len(" B) ")
        if user[x0:x0 + len(x)] != x or user[y0:y0 + len(y)] != y or not user.startswith(qf):
            raise RuntimeError(f"{it['id']}: choice candidates not where built")
        return user, len(a), [(x0, x0 + len(x), 0), (y0, y0 + len(y), 1)]
    if kind == "yn":
        v = rel["answer"] if order == 0 else rel["fbp"]
        s_ = qf.replace("___", v)
        user = YN43.format(s=s_)
        pre = user.index(s_)
        v0 = pre + qf.index("___")
        if user[v0:v0 + len(v)] != v:
            raise RuntimeError(f"{it['id']}: yes-or-no value not where built")
        return user, pre + len(a), [(v0, v0 + len(v), 0)]
    if kind in ("br", "let"):
        tpl = BRF_Q if kind == "br" else LET43
        user = tpl.format(desc=F)
        return user, tpl.index("{desc}"), []
    raise KeyError(kind)


def _run43(model_key: str, stage: str, cfg: dict, hf_vol, res_vol) -> dict:
    import hashlib

    import numpy as np
    import torch
    import transformers
    from jsp import tasks as T
    from jsp.ctx import token_batches
    from jsp.lens import LensOps
    from jsp.lm import LM, Batch

    P24, P25, P27, P30, P35 = _imp()
    R2, R20, LLOP, R16 = P25._mods()
    torch.set_grad_enabled(False)
    t_start = time.time()
    spec = R2.MODELS[model_key]
    smoke = stage == "smoke"
    tag = str(cfg.get("tag", ""))
    t_max = float(cfg.get("t_max", T_MAX))
    t_hard = float(cfg.get("t_hard", T_HARD))
    steps = list(STEPS if cfg.get("steps") is None else cfg["steps"])
    out_path = Path(PATHS["results"]) / "lw600" / "run43" / model_key / f"{stage}{tag}" / "results.json"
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

    result = {"lw600": "run43_probe", "model_key": model_key, "model_id": spec["model_id"], "lens_rev": lens_rev, "stage": stage, "tag": tag, "cfg": cfg,
              "t_max": t_max, "t_hard": t_hard, "load_s": t_load, "d_model": int(D), "n_layers": int(lm.n_layers), "steps": steps,
              "arms": {k: list(v) for k, v in ARMS.items()}, "bands": {k: [v[0], v[-1]] for k, v in BANDS.items()},
              "sha256": {n: hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest() for n, m in (("run25_probe", P25), ("run27_probe", P27), ("run30_probe", P30),
                                                                                                  ("run35_probe", P35))},
              "checks": {}, "seconds": {}, "skipped": [], "log": log_lines, "clean": {}, "conds": {}, "diag": {}, "eff": {}, "coords": {},
              "anchor": {}, "mem_gb": {}, "versions": {"torch": torch.__version__, "transformers": transformers.__version__}}

    def save() -> None:
        result["wall_s"] = time.time() - t_start
        result["usd_est"] = result["wall_s"] / 3600 * H100_USD_PER_HOUR
        R2._save_json(out_path, result)
        try:
            res_vol.commit()
        except Exception as e:  # noqa: BLE001
            print(f"res_vol.commit failed: {e!r}", flush=True)

    # ---------------------------------------------------------------- items; Run 25's and Run 30's functions compiled from their files
    FRAW = Path(PATHS["items_f"]).read_bytes()
    result["items_f_sha256"] = hashlib.sha256(FRAW).hexdigest()
    allit = json.loads(FRAW)["items"]
    by_id = {it["id"]: it for it in allit}
    by_bridge: dict = {}
    for it in allit:
        by_bridge.setdefault(it["bridge"], it)
    ids = list(cfg.get("ids") or [it["id"] for it in allit])
    if smoke:
        ids = list(cfg.get("smoke_ids") or SMOKE_IDS)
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
    one, firsts, cloze_fixed, enc_ids, span_pos, split_shared, fx, add_row = (F[k] for k in ("one", "firsts", "cloze_fixed", "enc_ids", "span_pos",
                                                                                                "split_shared", "fx", "add_row"))
    run_rows, row_tensors, read0, surface_whole = F["run_rows"], F["row_tensors"], F["read0"], F["surface_whole"]
    ns30 = {"torch": torch, "lm": lm, "tok": tok, "sig6": sig6, "coords2": P30.coords2, "INFO": INFO, "R20": R20, "code_prod": code_prod, "FMTS": P35.FMTS}
    G30 = P35.nested_closures(P30.__file__, "_run30", R30_FUNCS, ns30)
    clean_coords, px_fn, logged, r30_record = (G30[k] for k in R30_FUNCS)

    # >>> verbatim from run35_probe.py lines 238-260 (Run 30's item block), unchanged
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

    # ---------------------------------------------------------------- Run 43's rows (built by construction; filler and candidate spans known)
    def single_ids(forms) -> list:
        """the token ids of the forms that are one token each (no special tokens); Run 38's"""
        out_ = []
        for s_ in forms:
            t_ = tok(s_, add_special_tokens=False).input_ids
            if len(t_) == 1 and int(t_[0]) not in out_:
                out_.append(int(t_[0]))
        return out_

    YES, NO = single_ids(["yes", "Yes", " yes", " Yes"]), single_ids(["no", "No", " no", " No"])
    result["token_ids"] = {"yes": {str(t): tok.decode([t]) for t in YES}, "no": {str(t): tok.decode([t]) for t in NO}, "letters": {}}

    def add43(n_: int, name: str, kind: str, user: str, f_off: int, filler: str, cands, ptype: str, rel=None, order=None) -> int:
        text = lm.chat(user)
        u0 = text.find(user)
        if u0 < 0:
            raise RuntimeError(f"user text not found in the chat prompt ({name}, {INFO[n_]['id']})")
        c0, c1 = u0 + f_off, u0 + f_off + len(filler)
        if text[c0:c1] != filler:
            raise RuntimeError(f"filler not at its built offset ({name}, {INFO[n_]['id']})")
        ids_ = enc_ids(text)
        fpos = span_pos(text, c0, c1)
        if not fpos or fpos != list(range(fpos[0], fpos[-1] + 1)):
            raise RuntimeError(f"filler tokens empty or not contiguous ({name}, {INFO[n_]['id']}): {fpos}")
        cand = []
        for a0, a1, w in cands:
            ps = span_pos(text, u0 + a0, u0 + a1)
            if not ps:
                raise RuntimeError(f"no token covers candidate {user[a0:a1]!r} ({name}, {INFO[n_]['id']})")
            cand += [(p, w) for p in ps]
        cpos = sorted({p for p, _ in cand})
        if cpos and (min(cpos) <= fpos[-1] or set(cpos) & set(fpos)):
            raise RuntimeError(f"candidate tokens before the filler's end or overlapping it ({name}, {INFO[n_]['id']})")
        r = {"key": len(ROWS), "item": n_, "name": name, "kind": kind, "order": order, "text": text, "ids": ids_, "final": len(ids_) - 1, "fmt": "chat",
             "rel": rel, "desc": fpos, "fill0": fpos[0], "cand": cand, "cand_pos": cpos, "ptype": ptype, "c_fill": [c0, c1]}
        ROWS.append(r)
        INFO[n_]["rows43"][f"{name}|{ptype}"] = r["key"]
        return r["key"]

    MAIN, GATE = [], []
    for n_, it in enumerate(items):
        info = INFO[n_]
        desc, nm_b, nm_bp = it["desc"], it["bridge"], it["bp"]
        fills = {"D": desc, "N": nm_b, "DN": f"{desc}, {nm_b},", "Np": nm_bp}
        for pt in ("D", "N", "DN", "Np"):
            for r in range(3):
                u, fo, cs = build_user("prod", it, fills[pt], r)
                k_ = add43(n_, f"prod{r + 1}", "fprod", u, fo, fills[pt], cs, pt, rel=r)
                (GATE if pt == "Np" else MAIN).append(k_)
        for pt in ("D", "N"):
            for o in (0, 1):
                u, fo, cs = build_user("ch", it, fills[pt], 0, o)
                MAIN.append(add43(n_, f"ch{o}", "fch", u, fo, fills[pt], cs, pt, rel=0, order=o))
            for o in (0, 1):
                u, fo, cs = build_user("yn", it, fills[pt], 0, o)
                MAIN.append(add43(n_, f"yn{o}", "fyn", u, fo, fills[pt], cs, pt, rel=0, order=o))
        u, fo, cs = build_user("br", it, desc)
        MAIN.append(add43(n_, "br", "fbr", u, fo, desc, cs, "D"))
        lets = [str(nm_b).strip()[:1].upper(), str(nm_bp).strip()[:1].upper()]
        info["letters"] = lets
        info["let_ids"] = [single_ids([x_, " " + x_]) for x_ in lets] if lets[0] != lets[1] else [[], []]
        result["token_ids"]["letters"][it["id"]] = {x_: {str(t): tok.decode([t]) for t in single_ids([x_, " " + x_])} for x_ in lets}
        u, fo, cs = build_user("let", it, desc)
        MAIN.append(add43(n_, "let", "flet", u, fo, desc, cs, "D"))
    PRODDN = [k for k in MAIN if ROWS[k]["kind"] == "fprod" and ROWS[k]["ptype"] in ("D", "N")]

    # ---------------------------------------------------------------- anchor rows: Run 35's rows for the Run 35 items and the Run 36 items
    def anchor_rows(sub_ids: list):
        """run35_probe.py lines 261-291 (Run 27's rows, the bridge report, the entity choice), verbatim but for the item loop over sub_ids"""
        dk, bk, ek = [], [], []
        for i_ in sub_ids:
            n_ = ids.index(i_)
            it = items[n_]
            desc = it["desc"]
            # >>> verbatim from run35_probe.py lines 262-273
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
            # <<< verbatim
            INFO[n_]["rows"].update(rows)
            dk.extend(rows[k] for k in R35_ROW_NAMES)
        for i_ in sub_ids:
            n_ = ids.index(i_)
            k_ = add_row(n_, "br|chat", "fbr", lm.chat(P25.BRF_Q.format(desc=items[n_]["desc"])), "chat", desc=items[n_]["desc"])
            INFO[n_]["rows"]["br|chat"] = k_
            bk.append(k_)
        for i_ in sub_ids:
            n_ = ids.index(i_)
            it = items[n_]
            for order in (0, 1):
                ex, ey = (it["bridge"], it["bp"]) if order == 0 else (it["bp"], it["bridge"])
                k_ = add_row(n_, f"ent{order}|chat", "fent", lm.chat(P25.ENT_Q.format(desc=it["desc"], x=ex, y=ey)), "chat", order=order, desc=it["desc"])
                INFO[n_]["rows"][f"ent{order}|chat"] = k_
                ek.append(k_)
        for k_ in dk + bk + ek:
            r = ROWS[k_]
            r["cand"] = cands35(r)
            r["cand_pos"] = sorted({p for p, _ in r["cand"]})
            r["fill0"] = r["desc"][0]
            r["ptype"] = "anchor"
        return dk, bk, ek

    def cands35(r: dict) -> list:
        """run35_probe.py cands_of (lines 294-314), verbatim"""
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
        for c0, c1, w in P35.cand_chars(r["text"], kind, r["fmt"], x, y, sp_[1]):
            ps = span_pos(r["text"], c0, c1)
            if not ps:
                raise RuntimeError(f"row {nm_} of {it['id']}: no token covers candidate {(x, y)[w]!r}")
            out += [(p, w) for p in ps]
        return out

    A35 = [i for i in P25.E_IDS if i in ids]
    A36 = [i for i in R36_IDS if i in ids]
    ANK = {"r35": anchor_rows(A35), "r36": anchor_rows(A36)}
    bad_anchor = [(INFO[ROWS[k]["item"]]["id"], ROWS[k]["name"]) for g in ANK.values() for ks in g for k in ks
                  if ROWS[k]["desc"] != list(range(ROWS[k]["desc"][0], ROWS[k]["desc"][-1] + 1))]
    if bad_anchor:
        raise RuntimeError(f"anchor rows with non-contiguous descriptions: {bad_anchor[:4]}")

    # ---------------------------------------------------------------- answer tokens (AX, cosine) and the answer forms (split arms)
    def whole_forms(phrase: str) -> list:
        """run37_probe.py whole_forms (lines 632-637), verbatim: surface_whole of a phrase and of its first word (Run 29's)"""
        p = str(phrase or "").strip()
        if not p:
            return []
        return sorted(set(surface_whole(p)) | set(surface_whole(p.split()[0])))

    def ans_tok(phrases: list):
        for p in phrases:
            t_ = tok(" " + str(p), add_special_tokens=False).input_ids
            if len(t_) == 1:
                return int(t_[0]), f"one({p!r})"
        w0 = str(phrases[0]).split()[0]
        t_ = tok(" " + w0, add_special_tokens=False).input_ids
        if len(t_) == 1:
            return int(t_[0]), f"first word one({w0!r})"
        wf = whole_forms(phrases[0])
        if wf:
            return int(wf[0]), f"whole form {tok.decode([wf[0]])!r}"
        return None, "none"

    AXT, FORMS, ax_dropped, no_forms = {}, {}, [], []
    for n_, it in enumerate(items):
        for r, rel in enumerate(it["relations"]):
            a_, wa = ans_tok([rel["answer"]] + list(rel["accept"]))
            b_, wb = ans_tok([rel["fbp"]] + list(rel["fbp_accept"]))
            if a_ is None or b_ is None or a_ == b_:
                ax_dropped.append([it["id"], r + 1, wa, wb])
            else:
                AXT[(n_, r)] = (a_, b_, wa, wb)
            fm = sorted({t for p in [rel["answer"]] + list(rel["accept"]) + [rel["fbp"]] + list(rel["fbp_accept"]) for t in whole_forms(p)})
            if fm:
                FORMS[(n_, r)] = fm
            else:
                no_forms.append([it["id"], r + 1])
    result["ax_tokens"] = {f"{INFO[n_]['id']}|{r + 1}": [tok.decode([v[0]]), tok.decode([v[1]]), v[2], v[3]] for (n_, r), v in AXT.items()}
    result["ax_dropped"] = ax_dropped
    result["forms"] = {f"{INFO[n_]['id']}|{r + 1}": [tok.decode([t]) for t in v] for (n_, r), v in FORMS.items()}
    result["no_forms"] = no_forms
    result["ax_rows"] = {str(k): [ROWS[k]["rel"] + 1, tok.decode([AXT[(ROWS[k]["item"], ROWS[k]["rel"])][0]]), tok.decode([AXT[(ROWS[k]["item"], ROWS[k]["rel"])][1]])]
                         for k in PRODDN if (ROWS[k]["item"], ROWS[k]["rel"]) in AXT}
    AXK = [k for k in PRODDN if (ROWS[k]["item"], ROWS[k]["rel"]) in AXT]
    SPK = [k for k in PRODDN if (ROWS[k]["item"], ROWS[k]["rel"]) in FORMS]
    KEYSETS = {"main": MAIN, "ax": AXK, "split": SPK, "prodDN": PRODDN}

    EX = ids[:2]
    result.update({"ids": ids, "n": len(items), "groups": {inf["id"]: [inf["group"], inf["category"]] for inf in INFO},
                   "anchor_ids": {"r35": A35, "r36": A36},
                   "rows43": {str(r["key"]): {"item": INFO[r["item"]]["id"], "name": r["name"], "ptype": r["ptype"], "kind": r["kind"], "rel": r["rel"],
                                              "order": r["order"], "n_ids": len(r["ids"]), "fill0": r["fill0"], "fill_last": r["desc"][-1],
                                              "n_fill": len(r["desc"]), "n_cand": len(r["cand_pos"]), "c_fill": r.get("c_fill"),
                                              "fill0_tok": tok.decode([r["ids"][r["fill0"]]]),
                                              "fill_str": tok.decode(r["ids"][r["fill0"]: r["desc"][-1] + 1]),
                                              "cand_tok": [[tok.decode([r["ids"][p]]), w] for p, w in r["cand"]]}
                              for r in ROWS if r["ptype"] != "anchor"},
                   "rows_anchor": {str(r["key"]): {"item": INFO[r["item"]]["id"], "name": r["name"], "n_ids": len(r["ids"]), "fill0": r["fill0"],
                                                   "desc_last": r["desc"][-1], "n_desc": len(r["desc"]), "n_cand": len(r["cand_pos"])}
                                   for r in ROWS if r["ptype"] == "anchor"},
                   "examples": {INFO[ids.index(i_)]["id"]: {nm_: ROWS[k]["text"] for nm_, k in INFO[ids.index(i_)]["rows43"].items()} for i_ in EX},
                   "keysets": {k: len(v) for k, v in KEYSETS.items()}})
    log(f"loaded {model_key} lens {lens_rev} in {t_load:.0f}s; {len(items)} items; main rows {len(MAIN)}, gate rows {len(GATE)}, AX rows {len(AXK)} "
        f"(dropped item-relations {len(ax_dropped)}), split rows {len(SPK)} (no forms {len(no_forms)}); anchor rows r35 {sum(len(x) for x in ANK['r35'])}, "
        f"r36 {sum(len(x) for x in ANK['r36'])}; steps {steps}")
    for i_ in EX:
        n_ = ids.index(i_)
        for nm_, k in INFO[n_]["rows43"].items():
            r = ROWS[k]
            log(f"  PROMPT {i_} {nm_}: mask from token {r['fill0']} ({tok.decode([r['ids'][r['fill0']]])!r}), {len(r['ids'])} tokens, filler tokens "
                f"{len(r['desc'])}, candidate tokens {[tok.decode([r['ids'][p]]) for p in r['cand_pos']]}, text {r['text']!r}")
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
    VPX = {l: ops.atoms(l, uid_t, unit=False).float().contiguous() for l in WSB}

    def anchor_table(sub_ids: list) -> dict:
        """the lens-row table of Run 35 (or Run 36 Part 1): ops.atoms on that run's own sorted token set, placed at this run's indices"""
        u_ = sorted({INFO[ids.index(i_)][k] for i_ in sub_ids for k in ("tB", "tBp", "tC", "tCp")})
        if not u_:
            return {}
        u_t = torch.as_tensor(u_, device=dev)
        pos_ = torch.as_tensor([UPOS[t] for t in u_], device=dev)
        out_ = {}
        for l in WSB:
            g_ = torch.zeros_like(VPX[l])
            g_[pos_] = ops.atoms(l, u_t, unit=False).float().contiguous()
            out_[l] = g_
        return out_

    VAN = {"r35": anchor_table(A35), "r36": anchor_table(A36)}
    LLA = LLOP.ll_atoms(ops, uid_t[:, None])[:, 0].float().contiguous()
    aid = sorted({t for v in AXT.values() for t in v[:2]} | {t for v in FORMS.values() for t in v})
    APOS = {t: j for j, t in enumerate(aid)}
    aid_t = torch.as_tensor(aid if aid else [0], device=dev)
    FT = {l: ops.atoms(l, aid_t, unit=False).float().contiguous() for l in WSB}
    KMAX = max([len(v) for v in FORMS.values()] or [1])
    cos32 = {}
    for (n_, r), v in AXT.items():
        dB = VPX[COS_L][UPOS[INFO[n_]["tBp"]]] - VPX[COS_L][UPOS[INFO[n_]["tB"]]]
        dA = FT[COS_L][APOS[v[1]]] - FT[COS_L][APOS[v[0]]]
        cos32[f"{INFO[n_]['id']}|{r + 1}"] = sig6((dB * dA).sum() / (dB.norm() * dA.norm()).clamp_min(1e-12))
    result["cos32"] = cos32
    result["seconds"]["tables"] = time.time() - t0
    result["mem_gb"]["tables"] = mem()
    log(f"tables ({time.time() - t0:.0f}s): {len(uid)} entity tokens, {len(aid)} answer tokens (forms per item-relation <= {KMAX}); peak GPU {mem()} GB")
    save()

    # ---------------------------------------------------------------- reader, generation, records
    FGEN = {k_: (F_MAX_NEW, lambda txt, r: R20.state_done(txt, 1)) for k_ in ("fbr", "fprod")}  # run25_probe.py line 561, verbatim
    FGEN.update({k_: (GEN43, lambda txt, r: any(c_.isalpha() for c_ in txt)) for k_ in ("flet", "fyn")})  # Run 38's

    def read43(r: dict, lg) -> dict:
        """Run 38's read38 (flet, fyn), else Run 25's read0"""
        top = int(lg.argmax())
        if r["kind"] == "flet":
            lp = lg.log_softmax(-1)
            a_, b_ = INFO[r["item"]]["let_ids"]
            lo = (torch.logsumexp(lp[b_], 0) - torch.logsumexp(lp[a_], 0)) if a_ and b_ else None
            return {"lo": None if lo is None else round(float(lo), 4), "top": top}
        if r["kind"] == "fyn":
            lp = lg.log_softmax(-1)
            z = torch.logsumexp(lg[YES], 0) - torch.logsumexp(lg[NO], 0)
            return {"z": round(float(z), 4), "mass": round(float(lp[YES + NO].exp().sum()), 4), "top": top}
        return read0(r, lg)

    def rr(keys, edit_fn=None):
        return run_rows(keys, edit_fn, gen=FGEN, deadline=t_hard, reader=read43)

    def rec43(o: dict, n_: int) -> dict:
        info = INFO[n_]
        R_ = info["rows43"]
        rec = {}
        for nm_, k in R_.items():
            if k not in o:
                continue
            x, r = o[k], ROWS[k]
            if r["kind"] == "fprod":
                rec[nm_] = {"code": code_prod(R20, x.get("text", ""), info["rel"][r["rel"]]["sets"]), "lo": x["lo"], "lo_c": x.get("lo_c"),
                            "text": x.get("text", ""), "stop": x.get("stop")}
            elif r["kind"] == "fbr":
                rec[nm_] = {"code": code_prod(R20, x.get("text", ""), info["sets_br"]), "lo": x["lo"], "text": x.get("text", ""), "stop": x.get("stop")}
            elif r["kind"] == "flet":
                rec[nm_] = {"code": code_let(x.get("text", ""), info["letters"]), "lo": x["lo"], "text": x.get("text", ""), "stop": x.get("stop")}
        for pt in ("D", "N"):
            for base in ("ch", "yn"):
                ks = [R_.get(f"{base}{q}|{pt}") for q in (0, 1)]
                if all(k is not None and k in o for k in ks):
                    xs = [o[k] for k in ks]
                    rec[f"{base}|{pt}"] = {"z": [x["z"] for x in xs], "mass": [x["mass"] for x in xs], "top_s": [tok.decode([x["top"]]) for x in xs]}
                    if base == "yn":
                        rec[f"{base}|{pt}"].update({"ans": [code_yn(x.get("text", "")) for x in xs], "text": [x.get("text", "") for x in xs]})
        return rec

    def short(rec: dict, nm_: str) -> str:
        x = rec.get(nm_)
        if x is None:
            return "-"
        if "z" in x:
            return "z " + "/".join(f"{v:+.2f}" for v in x["z"]) + (f" {x['ans']}" if "ans" in x else "")
        return f"{x['code']} {x['text']!r}"

    def pos_mask43(rows_, b):
        """[B, T] bool: set N, from the first filler token to the end (generated positions included), candidate tokens excluded"""
        Tn = b.ids.shape[1]
        m = torch.zeros(len(rows_), Tn, dtype=torch.bool)
        lens_ = b.lengths.tolist()
        for j, r in enumerate(rows_):
            cset = set(r["cand_pos"])
            for p in range(r["fill0"], int(lens_[j])):
                if p not in cset:
                    m[j, p] = True
        return m.to(dev)

    COORD: dict = {}

    def coord_obs43(rows_, Tn: int, idx, store: dict):
        """observers at COORD_L: (c_B, c_B') = V^+ h on the raw rows at the last filler token and the final position of the prod rows"""
        js = [j for j, r in enumerate(rows_) if r["kind"] == "fprod" and r["ptype"] in PTYPES]
        if not js:
            return []
        jj = torch.as_tensor(js, device=dev)
        pp = torch.as_tensor([[rows_[j]["desc"][-1], rows_[j]["final"]] for j in js], device=dev)

        def obs(l):
            def fn(resid):
                if resid.shape[1] != Tn:
                    return resid
                h = resid[jj[:, None], pp].float()
                vB, vBp = VPX[l][idx["tB"][jj]][:, None, :], VPX[l][idx["tBp"][jj]][:, None, :]
                cB, cBp = P30.coords2(h, vB, vBp)
                for q, j in enumerate(js):
                    store.setdefault(str(rows_[j]["key"]), {})[str(l)] = [[sig6(cB[q, 0]), sig6(cBp[q, 0])], [sig6(cB[q, 1]), sig6(cBp[q, 1])]]
                return resid

            return fn

        return [(l, obs(l)) for l in COORD_L]

    def ans_tensors(rows_) -> dict:
        return {"tB": torch.as_tensor([APOS[AXT[(r["item"], r["rel"])][0]] for r in rows_], device=dev),
                "tBp": torch.as_tensor([APOS[AXT[(r["item"], r["rel"])][1]] for r in rows_], device=dev)}

    def form_index(rows_):
        AI = torch.full((len(rows_), KMAX), -1, dtype=torch.long)
        for j, r in enumerate(rows_):
            fm = FORMS[(r["item"], r["rel"])]
            AI[j, : len(fm)] = torch.as_tensor([APOS[t] for t in fm])
        return AI.to(dev)

    def px_delta(h, vB, vBp, t_):
        """px_fn's edit (run30_probe.py lines 445-446), unchanged: d = (c_clean,B' - c_B) v_B + (c_clean,B - c_B') v_B'"""
        cB, cBp = P30.coords2(h, vB, vBp)
        return (t_[:, 1] - cB)[:, None] * vB + (t_[:, 0] - cBp)[:, None] * vBp

    def split_fn(l: int, mask, idx, rows_, CCl, AI, part: str, diag):
        """the intermediate's PX edit d at the masked positions, split into P_A d (the projection on the row span of the answer forms' lens
        rows at the layer, run30_probe.proj_span) and d - P_A d; only the part `part` (A or R) is applied"""
        Tn = mask.shape[1]
        vBa, vBpa = VPX[l][idx["tB"]], VPX[l][idx["tBp"]]
        pad = AI < 0
        Arow = FT[l][AI.clamp_min(0)] * (~pad)[..., None].float()
        px_ref = px_fn(l, mask, idx, rows_, CCl, None, VPX)  # Run 30's own edit, for the check at step 0 (diag only)

        def fn(resid):
            if resid.shape[1] != Tn:
                return resid
            sel = mask.nonzero(as_tuple=False)
            if sel.numel() == 0:
                return resid
            r_ = sel[:, 0]
            h = resid[sel[:, 0], sel[:, 1]].float()
            t_ = CCl[sel[:, 0], sel[:, 1]]
            d = px_delta(h, vBa[r_], vBpa[r_], t_)
            X = torch.zeros(len(rows_), Tn, d.shape[-1], dtype=torch.float32, device=d.device)
            X[sel[:, 0], sel[:, 1]] = d
            dA = P30.proj_span(Arow, X, pad)[sel[:, 0], sel[:, 1]]
            del X
            dR = d - dA
            e = dA if part == "A" else dR
            if diag is not None:
                px_out = px_ref(resid)[sel[:, 0], sel[:, 1]].float()
                pxm = ((h + d).to(resid.dtype).float() - px_out).abs().amax(-1)
                dn = d.norm(dim=-1).clamp_min(1e-30)
                sumerr = ((dA + dR) - d).norm(dim=-1) / dn
                share = (dA * dA).sum(-1) / (dn * dn)
                for j, r in enumerate(rows_):
                    pm = r_ == j
                    if bool(pm.any()):
                        Aj = Arow[j][~pad[j]]
                        ipR = (dR[pm] @ Aj.T).abs()
                        ipH = (h[pm].norm(dim=-1, keepdim=True) * Aj.norm(dim=-1)[None]).clamp_min(1e-30)
                        cosR = ipR / (dR[pm].norm(dim=-1, keepdim=True) * Aj.norm(dim=-1)[None]).clamp_min(1e-30)
                        diag.setdefault(str(r["key"]), {})[str(l)] = [sig6(share[pm].mean()), sig6(cosR.max()), sig6((ipR / ipH).max()),
                                                                     sig6(sumerr[pm].max()), sig6(pxm[pm].max())]
            out_ = resid.clone()
            out_[sel[:, 0], sel[:, 1]] = (h + e).to(resid.dtype)
            return out_

        return fn

    def ll_fn(l: int, mask, idx, rows_, CCl, diag):
        """logit-lens exchange at equal norm: ||d_PX|| x / ||x||, x = LL(B') - LL(B), at the masked positions"""
        Tn = mask.shape[1]
        vBa, vBpa = VPX[l][idx["tB"]], VPX[l][idx["tBp"]]
        xa = LLA[idx["tBp"]] - LLA[idx["tB"]]
        xa = xa / xa.norm(dim=-1, keepdim=True).clamp_min(1e-12)

        def fn(resid):
            if resid.shape[1] != Tn:
                return resid
            sel = mask.nonzero(as_tuple=False)
            if sel.numel() == 0:
                return resid
            r_ = sel[:, 0]
            h = resid[sel[:, 0], sel[:, 1]].float()
            t_ = CCl[sel[:, 0], sel[:, 1]]
            d = px_delta(h, vBa[r_], vBpa[r_], t_)
            e = d.norm(dim=-1, keepdim=True) * xa[r_]
            if diag is not None:
                for j, r in enumerate(rows_):
                    pm = r_ == j
                    if bool(pm.any()):
                        diag.setdefault(str(r["key"]), {})[str(l)] = [sig6((e[pm].norm(dim=-1) / d[pm].norm(dim=-1).clamp_min(1e-30)).max())]
            out_ = resid.clone()
            out_[sel[:, 0], sel[:, 1]] = (h + e).to(resid.dtype)
            return out_

        return fn

    def arm_builder(op: str, layers, diag: dict, eff: dict, coord_store=None, VT=None, n1=None):
        def build(rows_, b, step):
            mk = pos_mask43(rows_, b)
            if step == 1 and n1 is not None:  # the mask at the first generated step (generated positions belong to the set)
                for j, r in enumerate(rows_):
                    n1[str(r["key"])] = [int(mk[j].sum()), int(b.lengths[j])]
            dg = diag if step == 0 else None
            if op == "AX":
                idx = ans_tensors(rows_)
                CC = clean_coords(b, idx, layers, FT)
                eds = [(l, px_fn(l, mk, idx, rows_, CC[l], dg, FT)) for l in layers]
            else:
                idx = row_tensors(rows_)
                VT_ = VPX if VT is None else VT
                CC = clean_coords(b, idx, layers, VT_)
                if op == "PX":
                    eds = [(l, px_fn(l, mk, idx, rows_, CC[l], dg, VT_)) for l in layers]
                elif op in ("SPLIT_A", "SPLIT_R"):
                    AI = form_index(rows_)
                    eds = [(l, split_fn(l, mk, idx, rows_, CC[l], AI, op[-1], dg)) for l in layers]
                elif op == "LL":
                    eds = [(l, ll_fn(l, mk, idx, rows_, CC[l], dg)) for l in layers]
                else:
                    raise KeyError(op)
            if step == 0:
                eds = [(l, logged(f, l, rows_, mk, eff)) for l, f in eds]
                if coord_store is not None:
                    eds = eds + coord_obs43(rows_, b.ids.shape[1], row_tensors(rows_), coord_store)
            return eds

        return build

    def reduce_eff(eff: dict) -> dict:
        """per row: number of edited positions at step 0 (the same at every layer, else a list) and mean ||delta|| / ||h|| per layer"""
        out_ = {}
        for k, v in eff.items():
            ns_ = sorted({x[0] for x in v.values()})
            out_[k] = {"n": ns_[0] if len(ns_) == 1 else ns_, "rr": {l: x[1] for l, x in v.items()}}
        return out_

    def run_clean() -> None:
        t0 = time.time()
        COORD["clean"] = {}

        def cb(rows_, b, step):
            return coord_obs43(rows_, b.ids.shape[1], row_tensors(rows_), COORD["clean"]) if step == 0 else []

        o = rr(MAIN, cb)
        o.update(rr(GATE, None))
        result["clean"] = {INFO[n_]["id"]: rec43(o, n_) for n_ in range(len(INFO))}
        result["coords"]["clean"] = COORD["clean"]
        if any(o[k].get("stop") == "t_hard" for k in MAIN + GATE if "stop" in o[k]):
            result["skipped"].append(["clean", "generation steps after t_hard"])
        cl = result["clean"]
        g = {}
        for pt in PTYPES:
            for r in range(3):
                g[f"prod{r + 1}|{pt}"] = sum(cl[i].get(f"prod{r + 1}|{pt}", {}).get("code") == "fB" for i in cl)
        for r in range(3):
            g[f"prod{r + 1}|Np(fBp)"] = sum(cl[i].get(f"prod{r + 1}|Np", {}).get("code") == "fBp" for i in cl)
        for pt in ("D", "N"):
            g[f"ch|{pt}"] = sum(1 for i in cl if f"ch|{pt}" in cl[i] and cl[i][f"ch|{pt}"]["z"][0] > 0 > cl[i][f"ch|{pt}"]["z"][1])
            g[f"yn|{pt}"] = sum(1 for i in cl if f"yn|{pt}" in cl[i] and cl[i][f"yn|{pt}"]["z"][0] > 0 > cl[i][f"yn|{pt}"]["z"][1])
        g["br|D"] = sum(cl[i].get("br|D", {}).get("code") == "B" for i in cl)
        g["let|D"] = sum(cl[i].get("let|D", {}).get("code") == "B" for i in cl)
        result["gate_counts"] = g
        result["seconds"]["clean"] = time.time() - t0
        result["mem_gb"]["clean"] = mem()
        log(f"clean ({time.time() - t0:.0f}s): right for B / B' (of {len(cl)}) {g}; peak GPU {mem()} GB")
        for i_ in EX:
            for nm_ in sorted(cl[i_]):
                log(f"  CLEAN {i_} {nm_}: {short(cl[i_], nm_)}")
        save()

    def run_arm(name: str) -> None:
        op, band, ks = ARMS[name]
        layers = BANDS[band]
        keys = KEYSETS[ks]
        t0 = time.time()
        diag, eff = {}, {}
        cst = {} if name == "IX|EARLY" else None
        n1: dict = {}
        o = rr(keys, arm_builder("AX" if op == "AX" else op, layers, diag, eff, cst, None, n1))
        result.setdefault("eff_n1", {})[name] = n1
        per = {INFO[n_]["id"]: rec43(o, n_) for n_ in range(len(INFO))}
        result["conds"][name] = per
        result["eff"][name] = reduce_eff(eff)
        if op in ("PX", "AX"):
            result["diag"][name] = {"clamp_err_max": max([x[l][6] for x in diag.values() for l in x] or [0.0])}
        elif op.startswith("SPLIT"):
            result["diag"][name] = diag
        else:
            result["diag"][name] = {"ll_over_px_norm_max": max([x[l][0] for x in diag.values() for l in x] or [0.0])}
        if cst is not None:
            result["coords"][name] = cst
        if any(o[k].get("stop") == "t_hard" for k in keys if "stop" in o[k]):
            result["skipped"].append([name, "generation steps after t_hard"])
        fl = {}
        for pt in PTYPES:
            v = [per[i][f"prod{r + 1}|{pt}"]["code"] == "fBp" for i in per for r in range(3) if f"prod{r + 1}|{pt}" in per[i]]
            if v:
                fl[f"prod|{pt}"] = round(float(np.mean(v)), 3)
        for pt in ("D", "N"):
            for base in ("ch", "yn"):
                v = [0.5 * (-per[i][f"{base}|{pt}"]["z"][0] + per[i][f"{base}|{pt}"]["z"][1]) > 0 for i in per if f"{base}|{pt}" in per[i]]
                if v:
                    fl[f"{base}|{pt}"] = round(float(np.mean(v)), 3)
        for nm_, cd in (("br|D", "Bp"), ("let|D", "Bp")):
            v = [per[i][nm_]["code"] == cd for i in per if nm_ in per[i]]
            if v:
                fl[nm_] = round(float(np.mean(v)), 3)
        result["seconds"].setdefault("conds", {})[name] = time.time() - t0
        result["mem_gb"][name] = mem()
        log(f"{name}: flip shares (all items, no gate) {fl}; diag {json.dumps(result['diag'][name])[:120] if not op.startswith('SPLIT') else ''}; "
            f"{time.time() - t0:.0f}s; peak GPU {mem()} GB")
        for i_ in EX:
            for nm_ in sorted(per[i_]):
                R43 = INFO[ids.index(i_)]["rows43"]
                k_ = R43.get(nm_, R43.get(nm_.replace("|", "0|", 1)))
                ne = result["eff"][name].get(str(k_), {}).get("n") if k_ is not None else None
                log(f"  ARM {name} {i_} {nm_}: clean {short(result['clean'].get(i_, {}), nm_)} -> edited {short(per[i_], nm_)}"
                    + (f" [edited positions {ne}]" if ne is not None else ""))
        save()

    def run_anchor() -> None:
        t0 = time.time()
        out_ = {}
        for g_, (dk, bk, ek) in ANK.items():
            if not dk:
                continue
            diag, eff = {}, {}
            bld = arm_builder("PX", WSB, diag, eff, None, VAN[g_])
            o = rr(dk, bld)
            o.update(rr(bk, bld))
            o.update(rr(ek, bld))
            recs = {}
            for i_ in (A35 if g_ == "r35" else A36):
                n_ = ids.index(i_)
                rec = r30_record(o, n_)
                R_ = INFO[n_]["rows"]
                kk = [R_[f"ent{q}|chat"] for q in (0, 1)]
                rec["entity|chat"] = {"z": [o[k]["z"] for k in kk], "mass": [o[k]["mass"] for k in kk], "top_s": [tok.decode([o[k]["top"]]) for k in kk]}
                recs[i_] = rec
            out_[g_] = {"recs": recs, "clamp_err_max": max([x[l][6] for x in diag.values() for l in x] or [0.0]),
                        "n_edit": {k: v["n"] for k, v in reduce_eff(eff).items()}}
            if any(o[k].get("stop") == "t_hard" for k in dk + bk + ek if "stop" in o[k]):
                result["skipped"].append(["anchor", f"{g_}: generation steps after t_hard"])
        result["anchor"] = out_
        result["seconds"]["anchor"] = time.time() - t0
        result["mem_gb"]["anchor"] = mem()
        log(f"anchor ({time.time() - t0:.0f}s): Run 35 items {len(A35)}, Run 36 items {len(A36)}; prod1 flips "
            f"{ {g_: sum(v['recs'][i]['prod1|chat']['code'] == 'fBp' for i in v['recs']) for g_, v in out_.items()} }")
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
            elif st == "anchor":
                run_anchor()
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


# ======================================================================================================= Modal app (Run 35's image + run35_probe.py)
if modal is not None:
    app = modal.App(os.environ.get("LW600_APP43", APP))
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
        .add_local_file(str(WS / ITEMS_F_REL), PATHS["items_f"])
    )
    SECRETS = [modal.Secret.from_name("huggingface-secret")]

    @app.function(image=_img, gpu="H100", volumes={"/cache": hf_vol, "/results": res_vol}, secrets=SECRETS,
                  timeout=MODAL_TIMEOUT_S, startup_timeout=STARTUP_TIMEOUT_S, memory=98304, cpu=8, scaledown_window=2)
    def run43(model_key: str, stage: str, cfg_json: str = "{}") -> dict:
        """Run 43: PX of the intermediate on described, named and described-and-named prompts, three relations, readers, bands, secondary arms"""
        return _run43(model_key, stage, json.loads(cfg_json or "{}"), hf_vol, res_vol)
