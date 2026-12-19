"""lw600 Run 49: the paper's ablation with a mean target on Qwen3.6-27B, on a published aphasia battery (TAB, Roll et al.) plus extended
items, two narratives and Run 44's NAME and RECOG readers. Pre-registration: LW600_prereg_run49.md (binding).
One container per call: app lw600-r49 (env LW600_APP49), functions run49_smoke (smoke) and run49 (production).

Reused by import (Modal hidden while importing): experiments/lw600/run44_probe.py. Its source is executed as a module with ONE line inserted,
"_R49_HOOK(locals())", right before its arm loop ("arms outer, readouts inner"); nothing else in it changes (the sha256 of the unpatched
source is saved in result["r49"]["src44_sha256"]). So Run 44's _run20 does everything it did: model and lens loading, the chat class means
MU["chat"] (Run 20's 300 chat-wrapped texts, folds averaged), the B sets a_name (NAME, 153 kept items of Run 5) and a_recog (RECOG), the
operators (make_edits: jin = R9C._jin_edit_u, jz = the same selection with a zero target, mms = _mms_edit_u), the generation loop run_set
(Run 5's loop: greedy, the edit at every real position of every step, the intact top-10 next tokens recomputed every step with
C.clean_top_tokens, no KV cache), the per-set step-0 removed ||delta|| / ||h|| (result["removed"][arm][set]), partial saves after every set
and arm, the t_max / t_hard time guards and the load watchdog.
What Run 49 adds:
  bands      41-47, 36-52, 24-39, 48-59 (28-59 is Run 44's); LAYERS recomputed; STREAMS r49_conn 140, r49_word 141, r49_sent 142,
             r49_rep 143, r49_narr 144 (the mms seed uses the stream)
  arms       INTACT clean; LIGHT jin 41-47; MEDIUM jin 36-52; HEAVY jin 28-59; EARLY jin 24-39; LATE jin 48-59 (k 10, chat means);
             CONTROL mms 28-59 (k 10, chat means, alpha calibrated in the smoke call, frozen, passed in the production cfg);
             HEAVY-ZERO jz 28-59 (Run 44's arm "jz|28-59|k10|zero"); ANCHOR-J jin 29-59 chat (Run 44's J arm), NAME only.
             Every arm twice in the order: phase NR (a_name, a_recog) for INTACT, HEAVY-ZERO, ANCHOR-J, HEAVY, LATE, EARLY, LIGHT, MEDIUM,
             CONTROL; then phase BAT (the battery sets) for INTACT, HEAVY, LATE, EARLY, LIGHT, CONTROL, MEDIUM, HEAVY-ZERO (CONTROL moved ahead of
             MEDIUM after the smoke call, on the orchestrator's instruction, so that a time-guard skip falls on MEDIUM first). text "none".
  sets       (the hook) the items of data/run49_items_v1.json, rendered in chat format with thinking off: no system message -> lm.chat(user)
             (the harness's own rendering); with the system line -> the tokenizer's chat template with enable_thinking=False. Every row
             generates greedily until the end-of-turn token (eos set of run_set) or its limit (connected 120, word / sentence / repetition
             40, narratives 180). They go through run_set with read "state" and n_words NOSTOP: state_done is wrapped so that it never
             stops a NOSTOP row (other rows unchanged), so the saved record has text_raw, n_new and stop ("eos" or "max").
  check      rendering: every no-system item and the first NAME prompt rendered through the tokenizer's template must be token-identical
             to lm.chat (result["r49"]["render"]); a mismatch saves and raises (mechanical failure).
  calibrate  (smoke, cfg r49_calibrate) lesion_formats.calibrate's logic: rJ = realised removed ||delta|| / ||h|| of HEAVY (jin 28-59 k10
             chat) on the 100 chat-wrapped neutral texts (csub, Run 20's); mms 28-59 at alpha 0.35 and 0.6, then up to 4 log-log secant
             steps until within CAL_TOL 0.10 of rJ; the closest trial is alpha. Production takes cfg r49_alpha.
  zipf       after _run20 returns: wordfreq zipf (en) of every alphabetic word of every Run 49 generated text (result["r49_zipf"]).
Results: /results/lw600/run44/<model>/<stage>_r49/results.json on the volume paperA-results (Run 44's path rule with the tag _r49; stages
"smk" and "run": the stage must not be "smoke", which would shrink Run 44's means and items). Analysis: run49_analyze.py.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import time
import types
from pathlib import Path

try:
    import modal
except ImportError:
    modal = None

_HERE = Path(__file__).resolve()
WS = _HERE.parents[2] if len(_HERE.parents) >= 3 else _HERE.parent
V1 = WS / "references" / "jspace-preference-v1"
CODE = "/root/lw600_code"
ITEMS49_REL = "experiments/lw600/data/run49_items_v1.json"
ITEMS49 = "/root/lw600_items/run49_items_v1.json"
HOOK_ANCHOR = "    # ---------------------------------------------------------------- arms outer, readouts inner\n    for a in arms:\n"
HOOK_LINE = "    _R49_HOOK(locals())\n"
NOSTOP = -49
CAL_TOL = 0.10  # lesion_formats.CAL_TOL
CAL_START = (0.35, 0.6)  # lesion_formats.calibrate's matched_scaled start values
SETS49 = ["r49_conn", "r49_word", "r49_sent", "r49_rep", "r49_narr"]
SET_OF = {"conn": "r49_conn", "word": "r49_word", "sent": "r49_sent", "rep": "r49_rep", "narr": "r49_narr"}
MAXNEW = {"r49_conn": 120, "r49_word": 40, "r49_sent": 40, "r49_rep": 40, "r49_narr": 180}
STREAMS49 = {"r49_conn": 140, "r49_word": 141, "r49_sent": 142, "r49_rep": 143, "r49_narr": 144}
NEW_BANDS = {"41-47": list(range(41, 48)), "36-52": list(range(36, 53)), "24-39": list(range(24, 40)), "48-59": list(range(48, 60))}
WORD_RE = r"[^\W\d_]+(?:['’][^\W\d_]+)*"  # alphabetic words (any script), internal apostrophes kept; also in run49_analyze.py
NR_SETS = ["a_name", "a_recog"]
NR_ORDER = ["INTACT", "HEAVY-ZERO", "ANCHOR-J", "HEAVY", "LATE", "EARLY", "LIGHT", "MEDIUM", "CONTROL"]
BAT_ORDER = ["INTACT", "HEAVY", "LATE", "EARLY", "LIGHT", "CONTROL", "MEDIUM", "HEAVY-ZERO"]  # CONTROL ahead of MEDIUM (orchestrator, with addendum 4)
SMOKE_NR = ["INTACT", "HEAVY-ZERO", "ANCHOR-J"]
SMOKE_BAT = ["INTACT", "HEAVY"]
SMOKE_IDS = ["conn_A01", "conn_A02", "conn_B01", "conn_B02", "word_A01", "word_A02", "word_B01", "word_B02", "sent_A01", "sent_A02", "sent_B01",
             "sent_B02", "rep_A01", "rep_A02", "rep_B01", "rep_B02", "narr_C01", "narr_C02"]


def _src44_path() -> str:
    p = f"{CODE}/run44_probe.py"
    return p if os.path.exists(p) else str(_HERE.parent / "run44_probe.py")


def patched_source(src: str) -> str:
    if src.count(HOOK_ANCHOR) != 1:
        raise RuntimeError(f"run44_probe.py: hook anchor found {src.count(HOOK_ANCHOR)} times (must be 1)")
    return src.replace(HOOK_ANCHOR, HOOK_LINE + HOOK_ANCHOR)


def _import_p44():
    p = _src44_path()
    src = open(p, encoding="utf-8").read()
    mod = types.ModuleType("run44_probe_imp49")
    mod.__file__ = p
    mod._R49_HOOK = lambda loc: None
    real = sys.modules.get("modal")
    sys.modules["modal"] = None
    try:
        exec(compile(patched_source(src), p, "exec"), mod.__dict__)
    finally:
        if real is not None:
            sys.modules["modal"] = real
        else:
            sys.modules.pop("modal", None)
    mod.SRC44_SHA = hashlib.sha256(src.encode("utf-8")).hexdigest()
    return mod


P44 = _import_p44()
A20 = P44.A20


def arm_specs(alpha=None) -> dict:
    """label -> Run 44 arm spec (A20); the arm name (result key) of the anchors is Run 44's"""
    S = {
        "INTACT": A20("clean", parts="B"),
        "LIGHT": A20("jin", "41-47", 10, "chat", "B"),
        "MEDIUM": A20("jin", "36-52", 10, "chat", "B"),
        "HEAVY": A20("jin", "28-59", 10, "chat", "B"),
        "EARLY": A20("jin", "24-39", 10, "chat", "B"),
        "LATE": A20("jin", "48-59", 10, "chat", "B"),
        "CONTROL": A20("mms", "28-59", 10, "chat", "B", alpha=alpha),
        "HEAVY-ZERO": dict(A20("jz", "28-59", 10, "chat", "B"), name=P44.ZARM),
        "ANCHOR-J": A20("jin", "29-59", 10, "chat", "B"),
    }
    for lb, s in S.items():
        s["text"] = "none"
        s["label"] = lb
    return S


LABEL_OF_NAME = {s["name"]: lb for lb, s in arm_specs().items()}


def order_keys(stage_smoke: bool) -> list:
    nr = SMOKE_NR if stage_smoke else NR_ORDER
    bat = SMOKE_BAT if stage_smoke else BAT_ORDER
    return [f"{lb}@NR" for lb in nr] + [f"{lb}@BAT" for lb in bat]


def install(stage_smoke: bool, alpha=None) -> list:
    """bands, LAYERS, STREAMS, B_SETS, SPEC and ORDER_B of the imported Run 44 module; state_done wrapped for NOSTOP rows"""
    P44.BANDS.update(NEW_BANDS)
    P44.LAYERS = sorted({l for v in P44.BANDS.values() for l in v})
    P44.STREAMS.update(STREAMS49)
    P44.B_SETS = list(NR_SETS) + list(SETS49)
    specs = arm_specs(alpha)
    keys = order_keys(stage_smoke)
    for k in keys:
        lb, ph = k.split("@")
        s = dict(specs[lb])
        s["phase"] = ph
        s["sets"] = (["a_name"] if lb == "ANCHOR-J" else list(NR_SETS)) if ph == "NR" else list(SETS49)
        P44.SPEC[k] = s
    P44.ORDER_B = list(keys)
    P44.ORDER_C = list(keys)
    P44.ORDER_BC = list(keys)
    if not getattr(P44.state_done, "_r49", False):
        orig = P44.state_done

        def state_done49(text, n_words=1):
            if n_words == NOSTOP:
                return False
            return orig(text, n_words)

        state_done49._r49 = True
        P44.state_done = state_done49
    return keys


def render(tok, user: str, system=None) -> str:
    """the tokenizer's chat template, thinking disabled (the switch lm.chat uses)"""
    msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": user}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)


def load_items(path: str, ids=None) -> dict:
    d = json.load(open(path, encoding="utf-8"))
    out = {}
    for sub, L in d["sets"].items():
        out[SET_OF[sub]] = [r for r in L if ids is None or r["id"] in ids]
    return out


def make_hook(cfg_outer: dict):
    def hook(loc: dict) -> None:
        import numpy as np

        lm, tok, aset, result, arms = loc["lm"], loc["tok"], loc["aset"], loc["result"], loc["arms"]
        text_eval, log, save, cfg = loc["text_eval"], loc["log"], loc["save"], loc["cfg"]
        t0 = time.time()
        r49 = result.setdefault("r49", {})
        r49["src44_sha256"] = P44.SRC44_SHA
        r49["hook"] = HOOK_LINE.strip()
        r49["labels"] = {a["name"]: a.get("label") for a in arms}
        ids = cfg.get("r49_ids")
        IT = load_items(ITEMS49, set(ids) if ids else None)
        # ---- rendering check
        chk, bad = [], []
        nos = [r["user"] for L in IT.values() for r in L if not r.get("system")]
        for u in nos:
            a_ = lm.encode([render(tok, u, None)]).ids[0].tolist()
            b_ = lm.encode([lm.chat(u)]).ids[0].tolist()
            chk.append(a_ == b_)
            if a_ != b_:
                bad.append(u)
        aset_name_prompt = aset["a_name"]["prompts"][0] if "a_name" in aset else None
        if aset_name_prompt is not None:  # the harness's own NAME prompt, re-rendered from its user text
            um = re.search(r"<\|im_start\|>user\n([\s\S]*?)<\|im_end\|>", aset_name_prompt)
            if um:
                a_ = lm.encode([render(tok, um.group(1), None)]).ids[0].tolist()
                b_ = lm.encode([aset_name_prompt]).ids[0].tolist()
                chk.append(a_ == b_)
                if a_ != b_:
                    bad.append("a_name[0]")
        sysm = [r for L in IT.values() for r in L if r.get("system")]
        same_sys = [render(tok, r["user"], r["system"]) == lm.chat(r["user"], system=r["system"]) for r in sysm]
        r49["render"] = {"n_checked": len(chk), "n_identical": int(sum(chk)), "all_identical": bool(chk) and all(chk), "mismatch": bad[:5],
                         "system_same_as_lm_chat_system": int(sum(same_sys)), "n_system": len(sysm),
                         "example_system": render(tok, sysm[0]["user"], sysm[0]["system"]) if sysm else None,
                         "example_nosystem": lm.chat(nos[0]) if nos else None}
        log(f"r49 rendering check: {sum(chk)}/{len(chk)} token-identical; system prompts equal to lm.chat(system=): {sum(same_sys)}/{len(sysm)}")
        if not r49["render"]["all_identical"]:
            save()
            raise RuntimeError("MECHANICAL: rendering check failed")
        # ---- Run 49 sets
        for sn in SETS49:
            L = IT.get(sn, [])
            prompts = [lm.chat(r["user"]) if not r.get("system") else render(tok, r["user"], r["system"]) for r in L]
            n = len(prompts)
            S = {"prompts": prompts, "rows": L, "fold": [i % 2 for i in range(n)], "read": "state", "max_new": MAXNEW[sn], "les_idx": list(range(n)),
                 "gold": [[] for _ in range(n)], "foil": [[] for _ in range(n)], "nw": [NOSTOP] * n}
            aset[sn] = S
            result["anomia"][sn] = {"read": "gen", "rows": L, "conds": {}, "example": prompts[0][-300:] if prompts else "", "les_idx": S["les_idx"],
                                    "prompts": prompts}
        log("r49 sets " + ", ".join(f"{sn} {len(aset[sn]['prompts'])}" for sn in SETS49))
        # ---- CONTROL's alpha
        ctrl = [a for a in arms if a["mode"] == "mms"]
        if cfg.get("r49_calibrate"):
            heavy = dict(arm_specs()["HEAVY"])
            cal = {"trials": [], "tol": CAL_TOL, "texts": "csub (Run 20's 100 chat-wrapped neutral texts, every third of 300)"}
            rh = text_eval(heavy, "csub")
            rJ = float(rh["removed"])
            cal["heavy"] = {"removed": rJ, "flip": rh["flip"], "kl": rh["kl"]}
            log(f"r49 calibration: HEAVY realised removed {rJ:.5f} (flip {rh['flip']:.4f}, kl {rh['kl']:.4f})")

            def realized(alpha):
                r_ = text_eval(dict(arm_specs(alpha)["CONTROL"]), "csub")
                cal["trials"].append({"alpha": float(alpha), "removed": float(r_["removed"]), "flip": r_["flip"], "kl": r_["kl"]})
                log(f"  mms 28-59 alpha {alpha:.4f}: removed {r_['removed']:.5f} (ratio to HEAVY {r_['removed'] / rJ:.4f}), flip {r_['flip']:.4f}")
                return float(r_["removed"])

            trials = [(a, realized(a)) for a in CAL_START]
            for _ in range(4):
                (a1, r1), (a2, r2) = sorted(trials, key=lambda t: abs(np.log(t[1] / rJ)))[:2]
                slope = (np.log(r2) - np.log(r1)) / (np.log(a2) - np.log(a1)) if a1 != a2 and r1 != r2 else 1.0
                alpha = float(np.clip(np.exp(np.log(a1) + (np.log(rJ) - np.log(r1)) / max(slope, 0.2)), 0.02, 3.0))
                r_new = realized(alpha)
                trials.append((alpha, r_new))
                if abs(r_new / rJ - 1) <= CAL_TOL:
                    break
            best = min(trials, key=lambda t: abs(np.log(t[1] / rJ)))
            cal.update({"alpha": float(best[0]), "ratio_heavy": rJ, "ratio_control": float(best[1]), "rel": float(best[1] / rJ),
                        "within_tol": bool(abs(best[1] / rJ - 1) <= CAL_TOL), "seconds": time.time() - t0})
            r49["calibration"] = cal
            for a in ctrl:
                a["alpha"] = float(best[0])
            log(f"r49 alpha {best[0]:.5f}: CONTROL removed {best[1]:.5f} vs HEAVY {rJ:.5f} (rel {best[1] / rJ:.4f}, within tol {cal['within_tol']})")
            save()
        elif ctrl:
            al = cfg.get("r49_alpha")
            if al is None:
                save()
                raise RuntimeError("CONTROL has no alpha (cfg r49_alpha)")
            for a in ctrl:
                a["alpha"] = float(al)
            r49["alpha_frozen"] = float(al)
        r49["hook_seconds"] = time.time() - t0
        save()

    return hook


def _zipf_all(result: dict) -> dict:
    try:
        from wordfreq import zipf_frequency
    except Exception:  # noqa: BLE001
        return {}
    ws = set()
    for sn in SETS49:
        for arm, c in result.get("anomia", {}).get(sn, {}).get("conds", {}).items():
            for o in c.values():
                ws.update(w.lower() for w in re.findall(WORD_RE, o.get("text_raw") or ""))
    return {w: float(zipf_frequency(w, "en")) for w in sorted(ws)}


def _run49(model_key: str, stage: str, cfg: dict, hf_vol, res_vol) -> dict:
    if stage == "smoke":
        raise RuntimeError("stage 'smoke' would shrink Run 44's means and items; use 'smk'")
    smk = stage == "smk"
    install(smk, cfg.get("r49_alpha"))
    P44._R49_HOOK = make_hook(cfg)
    cfg = dict(cfg)
    cfg["parts"] = "B"
    cfg.setdefault("text_parts", ["csub"])
    if smk:
        cfg.setdefault("r49_ids", SMOKE_IDS)
    r = P44._run20(model_key, stage, cfg, hf_vol, res_vol)
    r["lw600_run"] = "run49"
    r["r49_zipf"] = _zipf_all(r)
    if smk:
        for sn in SETS49:
            for arm, c in r.get("anomia", {}).get(sn, {}).get("conds", {}).items():
                for i, o in sorted(c.items(), key=lambda x: int(x[0])):
                    print(f"[sample] {arm} {sn} {r['anomia'][sn]['rows'][int(i)]['id']} n_new {o.get('n_new')} stop {o.get('stop')}: "
                          f"{(o.get('text_raw') or '')[:300]!r}", flush=True)
    return r


MODAL_TIMEOUT_S = int(os.environ.get("LW600_T49P", "3150"))
SMOKE_TIMEOUT_S = int(os.environ.get("LW600_T49S", "420"))
STARTUP_TIMEOUT_S = 90
if modal is not None:
    app = modal.App(os.environ.get("LW600_APP49", "lw600-r49"))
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
        .add_local_file(str(WS / P44.POOL_REL), P44.PATHS["pool"])
        .add_local_file(str(_HERE.parent / "lesion_formats.py"), f"{CODE}/lesion_formats.py")
        .add_local_file(str(_HERE.parent / "lesion_answers.py"), f"{CODE}/lesion_answers.py")
        .add_local_file(str(_HERE.parent / "run16_mhanomia.py"), f"{CODE}/run16_mhanomia.py")
        .add_local_file(str(_HERE.parent / "run19_ll_operator.py"), f"{CODE}/run19_ll_operator.py")
        .add_local_file(str(_HERE.parent / "run20_chatmu.py"), f"{CODE}/run20_chatmu.py")
        .add_local_file(str(_HERE.parent / "lesion_anomia.py"), f"{CODE}/lesion_anomia.py")
        .add_local_file(str(_HERE.parent / "run9c_lesion.py"), f"{CODE}/run9c_lesion.py")
        .add_local_file(str(_HERE.parent / "run9d_lesion.py"), f"{CODE}/run9d_lesion.py")
        .add_local_file(str(_HERE.parent / "run44_probe.py"), f"{CODE}/run44_probe.py")
        .add_local_file(str(WS / "experiments" / "lw600" / "data" / "anomia_items_v1.json"), "/root/lw600_items/anomia_items_v1.json")
        .add_local_file(str(WS / "experiments" / "lw600" / "data" / "run9a_fictional_v1.json"), "/root/lw600_items/run9a_fictional_v1.json")
        .add_local_file(str(WS / "experiments" / "lw600" / "data" / "run16_items_v1.json"), "/root/lw600_items/run16_items_v1.json")
        .add_local_file(str(WS / "experiments" / "lw600" / "data" / "run20c_th_keep.json"), "/root/lw600_items/run20c_th_keep.json")
        .add_local_file(str(WS / ITEMS49_REL), ITEMS49)
    )
    SECRETS = [modal.Secret.from_name("huggingface-secret")]
    _KW = dict(image=_img, gpu="H100", volumes={"/cache": hf_vol, "/results": res_vol}, secrets=SECRETS, startup_timeout=STARTUP_TIMEOUT_S,
               memory=98304, cpu=8, scaledown_window=2)

    @app.function(timeout=MODAL_TIMEOUT_S, **_KW)
    def run49(model_key: str, stage: str, cfg_json: str = "{}") -> dict:
        """Run 49 production: NAME / RECOG for every arm and the anchors, then the battery by arm"""
        out = _run49(model_key, stage, json.loads(cfg_json or "{}"), hf_vol, res_vol)
        out["modal_timeout_s"] = MODAL_TIMEOUT_S
        return out

    @app.function(timeout=SMOKE_TIMEOUT_S, **_KW)
    def run49_smoke(model_key: str, stage: str, cfg_json: str = "{}") -> dict:
        """Run 49 smoke: anchors' NAME, rendering check, CONTROL's alpha, two items per part for INTACT and HEAVY"""
        out = _run49(model_key, stage, json.loads(cfg_json or "{}"), hf_vol, res_vol)
        out["modal_timeout_s"] = SMOKE_TIMEOUT_S
        return out
