"""lw600 Run 27: which reader follows the early J swap, retrieval from memory or word output? Qwen3.6-27B, Gurnee et al.'s J-lens (neuronpedia
qwen-n1000). One container: app lw600-r27, function run27. Built from BRIEF_run27_build.md.

Why. In Run 24 Part F and Run 25 Part D the J swap of the middle entity at the description (B to B', layers 24-39, chat) closes 0.94 of the
step-0 log-odds gap of producing the answer f(B) (0.44 flips), while the lettered forced choice between f(B) and f(B') read from the same
edited activations closes 0.27 and never flips. That contrast confounds two things: production retrieves the answer from memory and outputs
a word, the choice has both answers in context and outputs a letter. Run 27 adds one reader that separates them: production of the answer
word with both candidate answers listed in context (prodcand1).

Items: Run 24 Part F's 34 kept items (run25_probe.E_IDS, data/run24_items_v1.json), relation 1 only. Three readers, each in plain (raw) and
chat format, all reading the same description:
  prod1      Run 24 Part F's prod1 prompt. Raw: "Fact: The capital of <description> is" (Run 16's cloze_fixed). Chat: the user turn
             "<q>\nFill in the blank. Reply with the missing word only." (STATE_Q), q = "The capital of <description> is ___.". Greedy, at
             most 12 new tokens, stops after the first content word (Run 20's state_done), coded by Run 24's coder: the first content word
             of the answer (run25_probe.code_prod: fBp, fB, Bp, B or other).
  choice1    Run 24 Part F's choice1 prompt, both orders (order 0: A = f(B), B = f(B')). Raw: "Question: <q> A) x B) y\nAnswer:"
             (run24_probe.CH_RAW). Chat: "<q> A) x B) y. Answer with A or B." (REC_Q). Step 0 only: z = LSE(A) - LSE(B) over the A and B
             tokens (with and without a leading space), the A/B probability mass and the top token.
  prodcand1  NEW. prod1's prompt with both candidate answers listed after the description and before the model answers, so the description
             and every token before it are prod1's (checked token by token for every item and format). Chat: PC_CHAT, " It is either x or
             y.", appended to prod1's user turn (after "Reply with the missing word only."). Raw: PC_RAW, ", which is either x or y,",
             inserted right after the description and before the template's final verb; the 8 person items' template ends in "was", so
             theirs reads ", which was either x or y,". Both orders (order 0: x = f(B), y = f(B')). Generated and coded as prod1.
  Example (pf_country_japan, order 0). Raw: "Fact: The capital of the country where Mount Fuji is located, which is either Tokyo or Paris,
  is". Chat user turn: "The capital of the country where Mount Fuji is located is ___.\nFill in the blank. Reply with the missing word only.
  It is either Tokyo or Paris."
Arms: Run 25 Part D's code paths, at every description token, layers 24-39, every decoding step (each step re-runs the prompt with the same
edits). run25_probe.py is not modified. Its module-level helpers and constants are imported, and the Part D functions, which live inside
run25_probe._run25 (swap_fn, patch_fn, patch_sources, d_builder, row_tensors; the runner run_rows, read0, batch_of, posmask, groups; the
prompt helpers add_row, cloze_fixed, firsts, one, enc_ids, span_pos, split_shared, fx), are compiled from run25_probe.py's own source,
unchanged (r25_closures), into a namespace that holds this run's state under Run 25's names. Two inline blocks of _run25 (the item set-up
and the difference-of-means directions) are copied verbatim; run27_test.py checks both against run25_probe.py.
  clean     no edit
  D|J|x1    Part D's closed-loop J swap: h <- h + a (u_B' - u_B), a = <h, u_B> recomputed from the edited stream at every layer and token
            (u_B, u_B' the unit J atoms of the leading-space tokens of B and B' at that layer); its a is recorded per prompt, layer and token
            at step 0, the dose schedule of the next two arms
  D|patch   Part D's full patch (the positive control): at layers 24-39 the residual at the last description token is replaced by the
            residual at B' (its last token) of the same prompt with B' named in place of the description (clean pass)
  D|J|x2    Part D's 2x: h <- h + 2 a_1x (u_B' - u_B), a_1x the J1x swap's recorded a
  D|DM|x1   Part D's activation-difference edit at J1x's norm: h <- h + s x / ||x||, s = a_1x ||u_B' - u_B||, x = the mean residual at B'
            minus the mean at B over Run 24's 8 neutral templates at that layer, so ||d|| equals the J1x swap's at every layer and token
Readouts per item, reader, format and arm: the generated text and its code (prod1; prodcand1 per order); the step-0 log-odds lo = log P(f(B'))
- log P(f(B)), log-sum-exp over the first tokens of their accepted forms (prod1; prodcand1 per order); z, the A/B mass and the top token
per order (choice1). Per arm, prompt and layer (step 0), Part D's diag: mean a/||h||, mean |a|, mean ||d||/||h||, mean ||d||, mean ||h||,
share a > 0 (the patch logs its displacement in the third and fourth places).
Gate (computed here and logged; run27_analyze.py applies it): the clean model answers f(B) in all three readers in both formats (prod1 codes
fB; the choice picks f(B) in both orders, z0 > 0 > z1; prodcand1 codes fB in both orders). Every arm runs on all 34 items, so Part D's
all-item numbers can be checked.
Checks: token-level prefix identity of prodcand1 and choice1 with prod1 through the last description token, per item and format (required
for prodcand1; expected for choice1 in chat only, since the raw choice starts with "Question: " where prod1 starts with "Fact: "); after
J1x, the largest relative difference between the recorded a of each prodcand1 and choice1 prompt and that of its prod1 prompt.
Order: clean, D|J|x1, D|patch, D|J|x2, D|DM|x1 (the pre-registered rule needs J1x and the patch first). A condition is not started after cfg
t_max (container time, model load included) and a started one stops its generation after t_hard; a 120 s model-load watchdog (cfg
load_kill) ends the container. Results under /lw600/run27/<model>/<stage><tag>/results.json on the volume paperA-results. Launcher:
run27_launch.py. Analysis: run27_analyze.py (pre-registered).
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
APP = "lw600-r27"
T_MAX, T_HARD, MODAL_TIMEOUT_S = 270.0, 330.0, 7 * 60
ARMS = ["D|J|x1", "D|patch", "D|J|x2", "D|DM|x1"]  # run order after the clean pass (run25_probe.parse_d names)
FMTS = ("raw", "chat")
READERS = ("prod1", "choice1", "prodcand1")
ROW_NAMES = ["prod1|raw", "prod1|chat", "ch0|raw", "ch1|raw", "ch0|chat", "ch1|chat", "pc0|raw", "pc1|raw", "pc0|chat", "pc1|chat"]
PC_CHAT = " It is either {x} or {y}."  # appended to prod1's chat user turn
PC_RAW = ", which {v} either {x} or {y},"  # inserted after the description in prod1's raw prompt; v: the template's final verb (is, was)
SMOKE_N = 2
# the functions defined inside run25_probe._run25 that this run compiles from run25_probe.py, unchanged
R25_FUNCS = ("one", "firsts", "cloze_fixed", "enc_ids", "span_pos", "split_shared", "fx", "add_row", "batch_of", "posmask", "groups", "read0",
             "run_rows", "row_tensors", "swap_fn", "patch_sources", "patch_fn", "d_builder")
# the names those functions read from their namespace (Run 25's closure variables and module globals), all provided by _run27
NS_KEYS = ("torch", "time", "Batch", "token_batches", "lm", "tok", "dev", "pad_id", "eos", "AB", "ABI", "R2", "t_start", "ROWS", "INFO", "items",
           "UPOS", "ATOM", "LLA", "rnd_pair", "DMV", "AJD", "PATCHV", "CL2", "dkeys", "result", "D_LAYERS", "desc_span", "equal_dose", "sig6")


def _p25():
    """run25_probe and run24_probe, imported with Modal hidden (neither file is modified)"""
    d = CODE if os.path.isdir(CODE) else str(_HERE.parent)
    if d not in sys.path:
        sys.path.insert(0, d)
    real = sys.modules.get("modal")
    sys.modules["modal"] = None
    try:
        import run24_probe as P24
        import run25_probe as P25
    finally:
        if real is not None:
            sys.modules["modal"] = real
        else:
            sys.modules.pop("modal", None)
    return P25, P24


def pc_raw_template(raw: str, x: str, y: str) -> str:
    """Run 24's relation template with the two candidates inserted right after the description, before the template's own final verb:
    "The capital of {X} is" -> "The capital of {X}, which is either x or y, is"; "The first name of {X} was" -> "..., which was either x or
    y, was" """
    head, _, verb = raw.rpartition(" ")
    if not head.endswith("{X}") or verb not in ("is", "was"):
        raise ValueError(f"template {raw!r} does not end with '{{X}} is' or '{{X}} was'")
    return head + PC_RAW.format(v=verb, x=x, y=y) + " " + verb


def r25_defs(path=None):
    """(path, {name: ast.FunctionDef}) of the functions defined directly inside run25_probe._run25, read from run25_probe.py"""
    import ast

    p = Path(path) if path else Path(_p25()[0].__file__)
    tree = ast.parse(p.read_text())
    f = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_run25")
    return p, {n.name: n for n in f.body if isinstance(n, ast.FunctionDef)}


def free_globals(fn) -> set:
    """the names a function, and every function or comprehension nested in it, loads as globals"""
    import dis

    out, todo = set(), [fn.__code__]
    while todo:
        co = todo.pop()
        out |= {ins.argval for ins in dis.get_instructions(co) if ins.opname in ("LOAD_GLOBAL", "LOAD_NAME")}
        todo.extend(c for c in co.co_consts if hasattr(c, "co_code"))
    return out


def r25_closures(ns: dict, names=R25_FUNCS, path=None) -> dict:
    """compile the named functions of run25_probe._run25 from run25_probe.py's own source, unchanged (its 'from __future__ import
    annotations' kept), into the namespace ns; their free names (Run 25's closure variables) resolve in ns, so every one must be a key of
    ns or a builtin. Returns {name: function}"""
    import __future__
    import ast
    import builtins

    p, defs = r25_defs(path)
    missing = [x for x in names if x not in defs]
    if missing:
        raise RuntimeError(f"run25_probe._run25 defines no {missing}")
    code = compile(ast.Module(body=[defs[x] for x in names], type_ignores=[]), str(p), "exec", flags=__future__.annotations.compiler_flag,
                   dont_inherit=True)
    exec(code, ns)
    free = set().union(*(free_globals(ns[x]) for x in names))
    unbound = sorted(x for x in free if x not in ns and not hasattr(builtins, x))
    if unbound:
        raise RuntimeError(f"Run 25's functions need names this run does not provide: {unbound}")
    return {x: ns[x] for x in names}


def score_of(rec: dict, reader: str):
    """the step-0 score toward f(B'): prod1 lo; prodcand1 the mean of lo over its two orders; choice1 0.5 (-z0 + z1) (None if missing)"""
    if reader == "choice1":
        z = rec.get("z") or [None, None]
        return None if None in z else 0.5 * (-z[0] + z[1])
    lo = rec.get("lo")
    if isinstance(lo, list):
        return None if (not lo or None in lo) else sum(lo) / len(lo)
    return lo


# ------------------------------------------------------------------------------------------------------------ the run
def _run27(model_key: str, stage: str, cfg: dict, hf_vol, res_vol) -> dict:
    import hashlib

    import numpy as np
    import torch
    import transformers
    from jsp import tasks as T
    from jsp.ctx import token_batches
    from jsp.lens import LensOps
    from jsp.lm import LM, Batch

    P25, P24 = _p25()
    R2, R20, LLOP, R16 = P25._mods()
    torch.set_grad_enabled(False)
    t_start = time.time()
    spec = R2.MODELS[model_key]
    smoke = stage == "smoke"
    tag = str(cfg.get("tag", ""))
    t_max = float(cfg.get("t_max", T_MAX))
    t_hard = float(cfg.get("t_hard", T_HARD))
    arms = list(ARMS if cfg.get("arms") is None else cfg["arms"])
    out_path = Path(PATHS["results"]) / "lw600" / "run27" / model_key / f"{stage}{tag}" / "results.json"
    log_lines: list = []
    D_LAYERS, E_WINDOWS, WLEN, DM_TEMPLATES, F_MAX_NEW = P25.D_LAYERS, P25.E_WINDOWS, P25.WLEN, P25.DM_TEMPLATES, P25.F_MAX_NEW
    first_words, code_prod = P25.first_words, P25.code_prod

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
    if any(l not in lens_layers for l in D_LAYERS):
        raise RuntimeError(f"lens has no Jacobian at layers {[l for l in D_LAYERS if l not in lens_layers]}")
    ops = LensOps(lm, lens, cache_layers=len(D_LAYERS) + 2)
    dev, D = lm.device, lm.d_model
    tok = lm.tok
    pad_id = int(tok.pad_token_id)
    eos = {int(tok.eos_token_id), int(T.eot_token_id(lm))}
    AB = {"A": R2._single_ids(lm, ["A", " A"]), "B": R2._single_ids(lm, ["B", " B"])}
    ABI = sorted(set(AB["A"]) | set(AB["B"]))

    result = {"lw600": "run27_probe", "model_key": model_key, "model_id": spec["model_id"], "lens_rev": lens_rev, "stage": stage, "tag": tag,
              "cfg": cfg, "t_max": t_max, "t_hard": t_hard, "load_s": t_load, "d_model": int(D), "n_layers": int(lm.n_layers),
              "lens_layers": [lens_layers[0], lens_layers[-1], len(lens_layers)], "layers": list(D_LAYERS), "arms": arms, "row_names": ROW_NAMES,
              "templates": {"STATE_Q": P25.STATE_Q, "REC_Q": P25.REC_Q, "CH_RAW": P24.CH_RAW, "PC_CHAT": PC_CHAT, "PC_RAW": PC_RAW,
                            "DM": DM_TEMPLATES},
              "r25_probe_sha256": hashlib.sha256(Path(P25.__file__).read_bytes()).hexdigest(),
              "r24_probe_sha256": hashlib.sha256(Path(P24.__file__).read_bytes()).hexdigest(), "r25_funcs": list(R25_FUNCS),
              "checks": {}, "seconds": {}, "skipped": [], "log": log_lines, "clean": {}, "conds": {}, "diag": {}, "gate": {},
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
    ROWS: list = []  # Run 25's row table: {"key", "item", "name", "kind", "order", "text", "ids", "final", "desc", "fmt", "rel"}
    INFO: list = []
    dkeys: list = []  # every row of every item, in ROW_NAMES order (the rows every condition runs)
    UPOS, ATOM, DMV, AJD, PATCHV, CL2 = {}, {}, {}, {}, {}, {}  # filled in place; CL2 (the complement patch's) stays empty
    ns = {"torch": torch, "time": time, "Batch": Batch, "token_batches": token_batches, "lm": lm, "tok": tok, "dev": dev, "pad_id": pad_id,
          "eos": eos, "AB": AB, "ABI": ABI, "R2": R2, "t_start": t_start, "ROWS": ROWS, "INFO": INFO, "items": items, "UPOS": UPOS, "ATOM": ATOM,
          "LLA": None, "rnd_pair": None,  # only swap_fn's LL and RND branches read these; this run has neither arm
          "DMV": DMV, "AJD": AJD, "PATCHV": PATCHV, "CL2": CL2, "dkeys": dkeys, "result": result, "D_LAYERS": D_LAYERS,
          "desc_span": P25.desc_span, "equal_dose": P25.equal_dose, "sig6": P25.sig6}
    if set(ns) != set(NS_KEYS):
        raise RuntimeError(f"namespace keys differ from NS_KEYS: {sorted(set(ns) ^ set(NS_KEYS))}")
    F = r25_closures(ns)
    one, firsts, cloze_fixed, enc_ids, span_pos, split_shared, fx, add_row = (F[k] for k in ("one", "firsts", "cloze_fixed", "enc_ids", "span_pos",
                                                                                                "split_shared", "fx", "add_row"))
    batch_of, run_rows, patch_sources, d_builder = F["batch_of"], F["run_rows"], F["patch_sources"], F["d_builder"]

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
        r1 = it["relations"][0]
        q1 = fx(r1["q"], desc)
        rows = {"prod1|raw": add_row(n_, "prod1|raw", "fprod", cloze_fixed("Fact: " + fx(r1["raw"], desc), r1["answer"])[0], "raw", desc=desc, rel=0),
                "prod1|chat": add_row(n_, "prod1|chat", "fprod", lm.chat(P25.STATE_Q.format(q=q1)), "chat", desc=desc, rel=0)}
        for order in (0, 1):
            x, y = (r1["answer"], r1["fbp"]) if order == 0 else (r1["fbp"], r1["answer"])
            rows[f"ch{order}|raw"] = add_row(n_, f"ch{order}|raw", "fch", P24.CH_RAW.format(q=q1, x=x, y=y), "raw", order=order, desc=desc)
            rows[f"ch{order}|chat"] = add_row(n_, f"ch{order}|chat", "fch", lm.chat(P25.REC_Q.format(q=q1, x=x, y=y)), "chat", order=order, desc=desc)
            rows[f"pc{order}|raw"] = add_row(n_, f"pc{order}|raw", "fprod", cloze_fixed("Fact: " + fx(pc_raw_template(r1["raw"], x, y), desc), r1["answer"])[0],
                                             "raw", order=order, desc=desc, rel=0)
            rows[f"pc{order}|chat"] = add_row(n_, f"pc{order}|chat", "fprod", lm.chat(P25.STATE_Q.format(q=q1) + PC_CHAT.format(x=x, y=y)), "chat",
                                              order=order, desc=desc, rel=0)
        info["rows"] = rows
        INFO.append(info)
        dkeys.extend(rows[k] for k in ROW_NAMES)
    result.update({"ids": ids, "n": len(items), "groups": {inf["id"]: [inf["group"], inf["category"]] for inf in INFO},
                   "rows": {str(r["key"]): {"item": INFO[r["item"]]["id"], "name": r["name"], "n_desc": len(r["desc"]), "n_ids": len(r["ids"])} for r in ROWS},
                   "examples": {k: ROWS[v]["text"] for k, v in INFO[0]["rows"].items()} if INFO else {}})
    # prefix identity: prodcand1 and choice1 against prod1, token by token through the last description token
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
    log(f"loaded {model_key} lens {lens_rev} in {t_load:.0f}s; {len(items)} items, {len(ROWS)} prompts; arms {arms}; prefix identity with prod1 through "
        f"the description (items): {result['checks']['prefix_identity']['counts']} of {len(INFO)}")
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

    # ---------------------------------------------------------------- unit J atoms of B, B', C, C' at layers 24-39 (Run 25's table)
    t0 = time.time()
    uid = sorted({INFO[n_][k] for n_ in range(len(INFO)) for k in ("tB", "tBp", "tC", "tCp")})
    UPOS.update({t: j for j, t in enumerate(uid)})
    uid_t = torch.as_tensor(uid, device=dev)
    ATOM.update({l: ops.atoms(l, uid_t).float().contiguous() for l in D_LAYERS})
    result["cos_uB_uBp"] = {inf["id"]: {str(l): round(float((ATOM[l][UPOS[inf["tB"]]] * ATOM[l][UPOS[inf["tBp"]]]).sum()), 4) for l in (24, 32, 39)}
                            for inf in INFO}
    result["seconds"]["atoms"] = time.time() - t0
    # >>> verbatim from run25_probe.py lines 561-561 (inside run25_probe._run25), unchanged
    FGEN = {k_: (F_MAX_NEW, lambda txt, r: R20.state_done(txt, 1)) for k_ in ("fbr", "fprod")}
    # <<< verbatim

    def r27_record(o: dict, n_: int) -> dict:
        info = INFO[n_]
        R_ = info["rows"]
        sets = info["rel"][0]["sets"]
        rec = {}
        for fmt in FMTS:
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
        return rec

    def summary(per: dict) -> dict:
        """flips per reader and format (prod1 and prodcand1 by the generated code, prodcand1 over item-orders; choice1 by the order-averaged
        score) and, when the clean pass exists, the closure: mean (arm - clean score) / mean (- clean score)"""
        cl = result.get("clean") or {}
        out = {}
        for fmt in FMTS:
            o_ = {"prod1": float(np.mean([per[i][f"prod1|{fmt}"]["code"] == "fBp" for i in per])),
                  "prodcand1": float(np.mean([c == "fBp" for i in per for c in per[i][f"prodcand1|{fmt}"]["code"]])),
                  "choice1": float(np.mean([(score_of(per[i][f"choice1|{fmt}"], "choice1") or 0) > 0 for i in per]))}
            clo = {}
            for rd in READERS:
                pairs = [(score_of(per[i][f"{rd}|{fmt}"], rd), score_of(cl[i][f"{rd}|{fmt}"], rd)) for i in per if i in cl]
                pairs = [(a, c) for a, c in pairs if a is not None and c is not None]
                den = float(np.mean([-c for _, c in pairs])) if pairs else float("nan")
                clo[rd] = round(float(np.mean([a - c for a, c in pairs])) / den, 4) if pairs and den > 0 else None
            out[fmt] = {"flip": {k: round(v, 4) for k, v in o_.items()}, "closure": clo}
        return out

    def gate_of(cl: dict) -> dict:
        rows_g = {}
        for i, c in cl.items():
            g = {}
            for fmt in FMTS:
                z = c[f"choice1|{fmt}"]["z"]
                g[f"prod1|{fmt}"] = int(c[f"prod1|{fmt}"]["code"] == "fB")
                g[f"choice1|{fmt}"] = int(z[0] > 0 and z[1] < 0)
                g[f"prodcand1|{fmt}"] = int(all(x == "fB" for x in c[f"prodcand1|{fmt}"]["code"]))
            rows_g[i] = g
        keys = [f"{rd}|{fmt}" for rd in READERS for fmt in FMTS]
        kept = [i for i in ids if i in rows_g and all(rows_g[i].values())]
        return {"rows": rows_g, "counts": {k: int(sum(g[k] for g in rows_g.values())) for k in keys}, "kept": kept, "n_kept": len(kept), "n": len(rows_g)}

    def a_identity() -> dict:
        """after J1x: the largest |a(prompt) - a(prod1)| / max |a(prod1)| over the description tokens and layers 24-39, per format, for
        prodcand1 and choice1 (None where the description token counts differ)"""
        out = {}
        for fmt in FMTS:
            o_ = {}
            for nm_ in ("pc", "ch"):
                worst, n_mis = 0.0, 0
                for inf in INFO:
                    R_ = inf["rows"]
                    for l in D_LAYERS:
                        a0 = AJD.get((R_[f"prod1|{fmt}"], l))
                        for q in (0, 1):
                            a1 = AJD.get((R_[f"{nm_}{q}|{fmt}"], l))
                            if a0 is None or a1 is None or a1.shape != a0.shape:
                                n_mis += 1
                                continue
                            worst = max(worst, float((a1 - a0).abs().max() / a0.abs().max().clamp_min(1e-9)))
                o_[nm_] = {"max_rel_diff": round(worst, 6), "n_shape_mismatch": n_mis}
            out[fmt] = o_
        return out

    def dm_setup() -> None:
        """the difference-of-means directions DMV at layers 24-39 (Run 25's code, verbatim)"""
        # >>> verbatim from run25_probe.py lines 765-794 (inside run25_probe._run25), unchanged
        t1 = time.time()
        DM_L = sorted({l for w in E_WINDOWS for l in range(w, w + WLEN)} | set(D_LAYERS))
        dm_rows = []
        for n_, it in enumerate(items):
            for ent in ("bridge", "bp"):
                for tpl in DM_TEMPLATES:
                    txt = tpl.replace("{X}", it[ent])
                    c0 = txt.index(it[ent])
                    sp = span_pos(txt, c0, c0 + len(it[ent]))
                    dm_rows.append((n_, ent, enc_ids(txt), sp[-1]))
        sums: dict = {}
        for g_ in token_batches(lm, [tok.decode(x[2]) for x in dm_rows], max_tokens=8000, max_rows=256):
            rr = [dm_rows[q] for q in g_]
            bb = batch_of([x[2] for x in rr])
            cp = torch.as_tensor([[x[3]] for x in rr], device=dev)
            ro = lm.run(bb, capture=DM_L, capture_pos=cp)
            for l in DM_L:
                hcap = ro.acts[l][:, 0].float()
                for q, x in enumerate(rr):
                    k_ = (x[0], x[1], l)
                    sums[k_] = sums.get(k_, 0) + hcap[q]
            del bb, ro
        dm_cos = {}
        for n_, inf in enumerate(INFO):
            dm_cos[inf["id"]] = {}
            for l in DM_L:
                dv = (sums[(n_, "bp", l)] - sums[(n_, "bridge", l)]) / len(DM_TEMPLATES)
                DMV[(n_, l)] = dv
                du = ATOM[l][UPOS[inf["tBp"]]] - ATOM[l][UPOS[inf["tB"]]]
                dm_cos[inf["id"]][str(l)] = round(float((dv * du).sum() / (dv.norm() * du.norm()).clamp_min(1e-9)), 4)
        # <<< verbatim
        result["dm_cos"] = dm_cos
        result["seconds"]["dm"] = time.time() - t1
        log(f"difference-of-means directions at layers {DM_L[0]}-{DM_L[-1]} ({time.time() - t1:.0f}s); cos(d, u_B' - u_B) median "
            f"{ {l: round(float(np.median([v[str(l)] for v in dm_cos.values()])), 3) for l in (24, 32, 39) if l in DM_L} }")

    def run_clean() -> None:
        t_c = time.time()
        o = run_rows(dkeys, None, gen=FGEN, deadline=t_hard)
        result["clean"] = {INFO[n_]["id"]: r27_record(o, n_) for n_ in range(len(INFO))}
        result["gate"] = gate_of(result["clean"])
        if any(o[k].get("stop") == "t_hard" for k in dkeys if "stop" in o[k]):
            result["skipped"].append(["clean", "generation steps after t_hard"])
        result["seconds"].setdefault("conds", {})["clean"] = time.time() - t_c
        g = result["gate"]
        log(f"clean: answers f(B) (items) {g['counts']}; gate keeps {g['n_kept']} of {g['n']}; median A/B mass raw "
            f"{np.median([m for v in result['clean'].values() for m in v['choice1|raw']['mass']]):.4f}, chat "
            f"{np.median([m for v in result['clean'].values() for m in v['choice1|chat']['mass']]):.4f} ({time.time() - t_c:.0f}s)")
        save()

    def run_arm(cond_s: str) -> None:
        cond = P25.parse_d(cond_s)
        if cond["kind"] == "patch" and not PATCHV:
            patch_sources()
        if cond["kind"] == "DM" and not DMV:
            dm_setup()
        if cond["kind"] != "patch" and not (cond["kind"] == "J" and cond["mult"] == 1) and any((dkeys[0], l) not in AJD for l in cond["layers"]):
            raise RuntimeError(f"{cond_s}: the 1x J swap has not run (no dose schedule)")
        t_c = time.time()
        diag: dict = {}
        o = run_rows(dkeys, d_builder(cond, diag), gen=FGEN, deadline=t_hard)
        per = {INFO[n_]["id"]: r27_record(o, n_) for n_ in range(len(INFO))}
        result["conds"][cond_s] = per
        result["diag"][cond_s] = diag
        if any(o[k].get("stop") == "t_hard" for k in dkeys if "stop" in o[k]):
            result["skipped"].append([cond_s, "generation steps after t_hard"])
        if cond_s == "D|J|x1":
            result["checks"]["a_identity"] = a_identity()
        s_ = summary(per)
        result.setdefault("quick", {})[cond_s] = s_
        dl = {}
        for l in (24, 28, 32, 36, 39):
            vals = [v[str(l)] for v in diag.values() if str(l) in v]
            if vals:
                dl[l] = round(float(np.mean([x[2] for x in vals])), 4)
        result["seconds"].setdefault("conds", {})[cond_s] = time.time() - t_c
        log(f"{cond_s}: " + "; ".join(f"{fmt} flips {s_[fmt]['flip']} closures {s_[fmt]['closure']}" for fmt in FMTS) + f"; ||d||/||h|| by layer {dl}"
            + (f"; a identity {result['checks']['a_identity']}" if cond_s == "D|J|x1" else "") + f" ({time.time() - t_c:.0f}s)")
        save()

    for cond_s in ["clean"] + arms:
        if time.time() - t_start > t_max:
            result["skipped"].append([cond_s, "t_max"])
            continue
        try:
            if cond_s == "clean":
                run_clean()
            else:
                run_arm(cond_s)
        except Exception as e:  # noqa: BLE001
            import traceback

            result.setdefault("errors", {})[cond_s] = traceback.format_exc()[-3000:]
            log(f"{cond_s}: ERROR {type(e).__name__}: {str(e)[:300]}")
            save()
    if result["skipped"]:
        log(f"skipped {len(result['skipped'])}: {result['skipped'][:5]}")
    result["done"] = True
    save()
    log(f"saved {out_path}, wall {result['wall_s'] / 60:.1f} min, usd est {result['usd_est']:.2f}")
    return json.loads(json.dumps(result, default=lambda o: o.item() if hasattr(o, "item") else (o.tolist() if hasattr(o, "tolist") else str(o))))


# ======================================================================================================= Modal app (Run 25's image)
if modal is not None:
    app = modal.App(os.environ.get("LW600_APP27", APP))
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
        .add_local_file(str(WS / ITEMS_F_REL), PATHS["items_f"])
    )
    SECRETS = [modal.Secret.from_name("huggingface-secret")]

    @app.function(image=_img, gpu="H100", volumes={"/cache": hf_vol, "/results": res_vol}, secrets=SECRETS,
                  timeout=MODAL_TIMEOUT_S, startup_timeout=1200, memory=98304, cpu=8, scaledown_window=2)
    def run27(model_key: str, stage: str, cfg_json: str = "{}") -> dict:
        """Run 27: prod1, choice1 and prodcand1 (raw and chat) under clean, J1x, the patch, J2x and DM1x (Run 25 Part D's code paths)"""
        return _run27(model_key, stage, json.loads(cfg_json or "{}"), hf_vol, res_vol)
