"""lw600 Run 61: Tiny-story passage test on the exact 96 born/died pairs of Run 57b.

Stays strictly consistent with Run 57b / Run 53:
  - Same 96 kept pairs in exact run57_rows_v1.json `rows_all` order (192 rows, 2-pair blocks so both questions of every pair share fold parity).
  - Same person, both questions (born / died), same two answer options (birth capital / death capital), raw completion (no chat template),
    exact Run 53 choice suffix `APP_TEXT = "\\nA. {a}\\nB. {b}\\nThe correct completion is option"`, both A/B orders, single-token " A" / " B".
  - Same cross-fitted position-class means MU (2 folds x 3 position classes, computed on each stream's base prompts), K=10, EK=10,
    make_edit53 (`raw_mean`, `raw_zero`, `rand_raw`) + BOTH-SPARED (`L0meanBS`, `L0zeroBS`) on the band of record (Qwen3.6-27B HEAVY 28-59;
    Gemma-3-27B-it FULL 24-57). Supports both J-lens (Run 57b) and J++ lens (Run 59 pairs) via cfg["lens"] in ("j", "jpp").

Five streams (3 versions with counterbalanced sentence order):
  1. `no_passage`  Exact Run 57b prompt: "Fact: The capital of the country where {person} {rel} is"
  2. `true_bd`     "Passage: {person} was born in {c_born}. {person} died in {c_died}.\\nAccording to the passage, the capital of the country where {person} {rel} is"
  3. `true_db`     "Passage: {person} died in {c_died}. {person} was born in {c_born}.\\nAccording to the passage, the capital of the country where {person} {rel} is"
  4. `swap_bd`     "Passage: {person} was born in {c_died}. {person} died in {c_born}.\\nAccording to the passage, the capital of the country where {person} {rel} is"
  5. `swap_db`     "Passage: {person} died in {c_born}. {person} was born in {c_died}.\\nAccording to the passage, the capital of the country where {person} {rel} is"

In every stream, Order 0 has A = passage-correct answer (real-world answer for no_passage / true_*; swapped country's capital for swap_*)
and B = the other option; Order 1 swaps A and B. Single-pass written first-token logits (W2: target = passage-correct, foil = other) are also
recorded on every stream under clean / rand_raw / L0mean / L0zero.

Results saved to volume `paperA-results` at `/lw600/run61/<model>/<stage><tag>/results.json`.
"""
from __future__ import annotations

import hashlib
import importlib.util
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
ITEMS = "/root/lw600_items"
ROWS_FILE = "run57_rows_v1.json"

APP_TEXT = "\nA. {a}\nB. {b}\nThe correct completion is option"
THE_COUNTRIES = {"Czech Republic", "Netherlands", "United Kingdom", "United States"}

STREAMS = ("no_passage", "true_bd", "true_db", "swap_bd", "swap_db")
STREAM_IDS = {"no_passage": 61, "true_bd": 62, "true_db": 63, "swap_bd": 64, "swap_db": 65}

MODEL_IDS = {
    "qwen27": "Qwen/Qwen3.6-27B",
    "gemma27": "google/gemma-3-27b-it",
}
BANDS = {
    "qwen27": {"REC": "HEAVY", "HEAVY": list(range(28, 60))},
    "gemma27": {"REC": "FULL", "FULL": list(range(24, 58))},
}
BAND_CODE = {"HEAVY": 5, "FULL": 6}
OP_CODE = {"raw_mean": 1, "raw_zero": 2, "rand_raw": 5}
ARMS_DEFAULT = ("clean", "rand_raw", "L0mean", "L0zero", "L0meanBS", "L0zeroBS")

JPP_LENS_SPEC = {
    "qwen27": ("neuronpedia/jacobian-lens", "qwen3.6-27b/jpp/Salesforce-wikitext/Qwen3.6-27B_jpp_lens.pt", ["main"]),
}

K_TOP = 10
EK_TOP = 10
SMOKE_PAIRS = 12
USD_PER_MIN = 0.095


def country_phrase(country: str) -> str:
    return f"the {country}" if country in THE_COUNTRIES else country


def build_stream_rows(rows_doc: dict, n_pairs: int | None = None, task: str = "two_hop") -> dict[str, list[dict]]:
    """Build exact 192-row (or 2*n_pairs smoke) specs for all 5 streams in run57_rows_v1.json `rows_all` order.
    task='two_hop': Run 57b CH2 (capital of the country where person born/died, capital options).
    task='hop1':    Run 57b CHB (country where person born/died, country options)."""
    assert task in ("two_hop", "hop1"), f"unknown task {task}"
    pairs_by_id = {p["pair_id"]: p for p in rows_doc["pairs"]}
    row_ids = list(rows_doc["rows_all"])
    if n_pairs is not None:
        row_ids = row_ids[: 2 * int(n_pairs)]

    out: dict[str, list[dict]] = {s: [] for s in STREAMS}
    for idx, rid in enumerate(row_ids):
        pid, side = rid[:-1], rid[-1]
        assert side in ("a", "b"), f"unexpected row id {rid}"
        p = pairs_by_id[pid]
        person = p["cue"]
        born_c, died_c = p["a"]["bridge"], p["b"]["bridge"]
        born_ans, died_ans = p["a"]["answer"], p["b"]["answer"]
        rel = p[side]["rel"]
        other_side = "b" if side == "a" else "a"
        if task == "hop1":
            real_ans = p[side]["bridge"]
            real_other = p[other_side]["bridge"]
            p_none = p[side]["hop1_prompt"]
            q_pass = f"According to the passage, the country where {person} {rel} is"
        else:
            real_ans = p[side]["answer"]
            real_other = p[other_side]["answer"]
            p_none = p[side]["prompt"]
            q_pass = f"According to the passage, the capital of the country where {person} {rel} is"
        fold = idx % 2

        born_c_phr = country_phrase(born_c)
        died_c_phr = country_phrase(died_c)

        # 2. true_bd & true_db: passage states both true facts
        s_true_born = f"{person} was born in {born_c_phr}."
        s_true_died = f"{person} died in {died_c_phr}."
        p_true_bd = f"Passage: {s_true_born} {s_true_died}\n{q_pass}"
        p_true_db = f"Passage: {s_true_died} {s_true_born}\n{q_pass}"

        # 3. swap_bd & swap_db: passage swaps the two countries
        s_swap_born = f"{person} was born in {died_c_phr}."
        s_swap_died = f"{person} died in {born_c_phr}."
        p_swap_bd = f"Passage: {s_swap_born} {s_swap_died}\n{q_pass}"
        p_swap_db = f"Passage: {s_swap_died} {s_swap_born}\n{q_pass}"

        specs = {
            "no_passage": (p_none, real_ans, real_other),
            "true_bd": (p_true_bd, real_ans, real_other),
            "true_db": (p_true_db, real_ans, real_other),
            "swap_bd": (p_swap_bd, real_other, real_ans),
            "swap_db": (p_swap_db, real_other, real_ans),
        }
        for sname, (prompt, corr, foil) in specs.items():
            out[sname].append({
                "idx": idx,
                "row_id": rid,
                "pair_id": pid,
                "side": side,
                "fold": fold,
                "person": person,
                "rel": rel,
                "born_country": born_c,
                "died_country": died_c,
                "born_answer": born_ans,
                "died_answer": died_ans,
                "prompt": prompt,
                "correct": corr,
                "foil": foil,
                "real_answer": real_ans,
                "real_other": real_other,
                "swapped": sname.startswith("swap_"),
            })
    return out


def verify_same_half(rows: list[dict]) -> dict:
    by: dict[str, set[int]] = {}
    for r in rows:
        by.setdefault(r["pair_id"], set()).add(int(r["fold"]))
    bad = sorted(k for k, v in by.items() if len(v) != 1)
    return {"ok": not bad, "bad": bad, "n_pairs": len(by)}


def _imp(modname: str, fname: str):
    p = f"{CODE}/{fname}" if os.path.exists(f"{CODE}/{fname}") else str(_HERE.parent / fname)
    real = sys.modules.get("modal")
    sys.modules["modal"] = None
    try:
        spec = importlib.util.spec_from_file_location(modname, p)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    finally:
        if real is not None:
            sys.modules["modal"] = real
        else:
            sys.modules.pop("modal", None)
    return mod


def _cloze_fixed(tok, prompt: str, answer: str, other: str) -> tuple[str, int, int]:
    """Exact Run 34 / Run 53 _cloze_fixed rule for base prompt + first tokens of answer and foil."""
    fed = prompt.rstrip()
    lead = " " if (fed != prompt or (fed and fed[-1].isalnum())) else ""
    ids_a = tok(lead + answer, add_special_tokens=False).input_ids
    fixed = lead == " " and len(ids_a) >= 2 and tok.decode([ids_a[0]]) == " "
    if fixed:
        fed_out = fed + " "
        tid_a = int(tok(answer, add_special_tokens=False).input_ids[0])
        tid_b = int(tok(other, add_special_tokens=False).input_ids[0])
    else:
        fed_out = fed
        tid_a = int(ids_a[0])
        tid_b = int(tok(lead + other, add_special_tokens=False).input_ids[0])
    return fed_out, tid_a, tid_b


def option_first_tokens(tok, a: str, b: str, app_ids: list[int]) -> tuple[int, int]:
    """Exact Run 57 option_first_tokens using character offsets of APP_TEXT."""
    text = APP_TEXT.format(a=a, b=b)
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    ids = [int(t) for t in enc["input_ids"]]
    if ids != [int(t) for t in app_ids]:
        raise RuntimeError("R61: appended ids differ from tokenization of APP_TEXT")
    offs = enc["offset_mapping"]
    sa = len("\nA. ")
    sb = len("\nA. " + a + "\nB. ")
    out = []
    for st in (sa, sb):
        k = next(k for k, (s0, e0) in enumerate(offs) if e0 > st)
        out.append(k)
    return ids[out[0]], ids[out[1]]


def ex_both_spared(ex, app_mask, sp4):
    """Run 57 ex_both_spared57: append 4 spared token columns at appended positions, duplicate col 0 elsewhere."""
    import torch

    app = app_mask.to(ex.device)
    B, T, _ = ex.shape
    first = ex[..., :1].expand(B, T, 4)
    sp = sp4.to(ex.device)[:, None, :].expand(B, T, 4)
    extra = torch.where(app[..., None], sp, first)
    return torch.cat([ex, extra], -1).contiguous()


def _env_info() -> dict:
    out = {}
    try:
        import torch
        import transformers

        out["torch"] = torch.__version__
        out["transformers"] = transformers.__version__
        out["cuda"] = torch.version.cuda
        out["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
        out["tf32_matmul"] = bool(torch.backends.cuda.matmul.allow_tf32)
        out["tf32_cudnn"] = bool(torch.backends.cudnn.allow_tf32)
    except Exception as e:  # noqa: BLE001
        out["error"] = repr(e)[:200]
    return out


def _run61(model_key: str, stage: str, cfg: dict, hf_vol, res_vol) -> dict:
    import numpy as np
    import torch
    from jsp.ctx import token_batches
    from jsp.exps import common as C
    from jsp.exps import stage2 as S2
    from jsp.lens import LensOps
    from jsp.lm import LM, Batch

    R2 = _imp("lesion_formats_imp61", "lesion_formats.py")
    P53 = _imp("run53_probe_imp61", "run53_probe.py")

    torch.set_grad_enabled(False)
    t_start = time.time()
    smoke = stage == "smoke"
    tag = str(cfg.get("tag", ""))
    lens_kind = str(cfg.get("lens", "j"))
    task = str(cfg.get("task", "two_hop"))
    t_max = float(cfg.get("t_max", 720 if smoke else 3000))
    t_hard = float(cfg.get("t_hard", t_max + 120))
    arms = list(cfg.get("arms") or ARMS_DEFAULT)
    streams_to_run = list(cfg.get("streams") or STREAMS)
    n_pairs = int(cfg.get("n_pairs", SMOKE_PAIRS if smoke else 96))

    band_name = BANDS[model_key]["REC"]
    layers = BANDS[model_key][band_name]

    task_sfx = f"_{task}" if task != "two_hop" else ""
    out_path = Path("/results") / "lw600" / "run61_stories" / model_key / f"{stage}_{lens_kind}{task_sfx}{tag}" / "results.json"
    log_lines: list[str] = []

    def log(msg: str) -> None:
        line = f"[{time.time() - t_start:7.1f}s] {msg}"
        print(line, flush=True)
        log_lines.append(line)

    for v_ in (hf_vol, res_vol):
        try:
            v_.reload()
        except Exception as e:  # noqa: BLE001
            print(f"volume reload skipped: {e!r}", flush=True)

    # Load model & lens
    spec = R2.MODELS[model_key]
    lm = LM(spec["model_id"])
    if lens_kind == "j":
        lens, lens_rev = R2._load_lens(*spec["jlens"])
    elif lens_kind == "jpp":
        lens, lens_rev = R2._load_lens(*JPP_LENS_SPEC[model_key])
    else:
        raise ValueError(f"unknown lens kind: {lens_kind}")

    lens_layers = sorted(int(l) for l in lens.jacobians)
    missing_l = [l for l in layers if l not in lens_layers]
    if missing_l:
        raise RuntimeError(f"lens missing layers: {missing_l}")
    ops = LensOps(lm, lens, cache_layers=len(layers) + 2)
    dev, D, tok = lm.device, lm.d_model, lm.tok
    pad_id = int(tok.pad_token_id)
    t_load = time.time() - t_start

    idA_l = tok(" A", add_special_tokens=False).input_ids
    idB_l = tok(" B", add_special_tokens=False).input_ids
    if len(idA_l) != 1 or len(idB_l) != 1:
        raise RuntimeError(f"letter tokens not single: A={idA_l}, B={idB_l}")
    idA, idB = int(idA_l[0]), int(idB_l[0])

    # Load exact Run 57b rows
    rows_path = f"{ITEMS}/{ROWS_FILE}" if os.path.exists(f"{ITEMS}/{ROWS_FILE}") else str(_HERE.parent / "data" / ROWS_FILE)
    rows_doc = json.loads(Path(rows_path).read_text())
    rows_sha = hashlib.sha256(Path(rows_path).read_bytes()).hexdigest()
    stream_rows = build_stream_rows(rows_doc, n_pairs=n_pairs, task=task)

    result = {
        "lw600_run": "run61_stories",
        "task": task,
        "model_key": model_key,
        "model_id": spec["model_id"],
        "lens_kind": lens_kind,
        "lens_rev": lens_rev,
        "band": band_name,
        "layers": layers,
        "stage": stage,
        "tag": tag,
        "n_pairs": n_pairs,
        "rows_sha256": rows_sha,
        "arms": arms,
        "streams": streams_to_run,
        "letters": {"A": idA, "B": idB},
        "env": _env_info(),
        "load_s": t_load,
        "checks": {},
        "examples": {},
        "rows_meta": {},
        "conds": {},
        "timing": {},
        "errors": {},
        "skipped": [],
        "log": log_lines,
    }

    def save() -> None:
        result["wall_s"] = time.time() - t_start
        result["usd_est"] = result["wall_s"] / 60 * USD_PER_MIN
        R2._save_json(out_path, result)
        try:
            res_vol.commit()
        except Exception as e:  # noqa: BLE001
            print(f"res_vol.commit failed: {e!r}", flush=True)

    log(f"loaded {model_key} ({lens_kind}, rev={lens_rev}) in {t_load:.1f}s; band={band_name} ({layers[0]}-{layers[-1]}); n_pairs={n_pairs}")

    # Build base streams (W2), cross-fitted position-class means MU, and choice batches (CH2)
    def compute_class_means(prompts: list[str], folds: list[int]) -> dict[int, torch.Tensor]:
        acc = {l: torch.zeros(6, D, dtype=torch.float64, device=dev) for l in layers}
        cnt = torch.zeros(6, dtype=torch.float64, device=dev)
        for bidx in token_batches(lm, prompts, max_tokens=12000, max_rows=64):
            b = lm.encode([prompts[i] for i in bidx])
            attn = b.attn.bool()
            cls = R2._position_classes(attn)
            W = R2._class_onehot(cls, torch.as_tensor([folds[i] for i in bidx], device=dev))
            cnt += W.sum((0, 1)).double()
            lm.run(b, edits=[(l, R2._class_observer(l, W, acc)) for l in layers])
            del b
        if bool((cnt <= 0).any()):
            raise RuntimeError(f"empty position class in MU: {cnt.tolist()}")
        return {l: (s / cnt[:, None]).float().reshape(2, 3, D) for l, s in acc.items()}

    ST: dict[str, dict] = {}
    t_prep = time.time()
    for sn in streams_to_run:
        rows = stream_rows[sn]
        sh = verify_same_half(rows)
        if not sh["ok"]:
            raise RuntimeError(f"same_half failed for {sn}: {sh}")
        feds, tgts, foils = [], [], []
        for r in rows:
            fed, tid, fid = _cloze_fixed(tok, r["prompt"], r["correct"], r["foil"])
            feds.append(fed)
            tgts.append(tid)
            foils.append(fid)
        folds = [int(r["fold"]) for r in rows]

        # Cross-fitted class means on base stream (exact Run 34/53/57b rule)
        mu_s = compute_class_means(feds, folds)

        # Base stream batches (W2)
        base_batches = []
        for bi, bidx in enumerate(token_batches(lm, feds, max_tokens=12000, max_rows=64)):
            b = lm.encode([feds[i] for i in bidx])
            attn = b.attn.bool()
            cls = R2._position_classes(attn)
            ex = C.clean_top_tokens(lm, b, EK_TOP)
            fo = torch.as_tensor([1 - folds[i] for i in bidx], device=dev)
            base_batches.append({"bi": bi, "bidx": list(bidx), "b": b, "attn": attn, "cls": cls, "ex": ex, "fo": fo})

        # Choice batches (both A/B orders) mirroring base batches exactly as Run 53/57b
        ch_orders = []
        opt_bad = 0
        for order in (0, 1):
            batches_o = []
            for B_ in base_batches:
                crows = []
                for pb, i in enumerate(B_["bidx"]):
                    n0 = int(B_["b"].lengths[pb])
                    pre = [int(t) for t in B_["b"].ids[pb, :n0].tolist()]
                    r = rows[i]
                    a_txt, b_txt = (r["correct"], r["foil"]) if order == 0 else (r["foil"], r["correct"])
                    app = [int(t) for t in tok(APP_TEXT.format(a=a_txt, b=b_txt), add_special_tokens=False).input_ids]
                    ta, tb = option_first_tokens(tok, a_txt, b_txt, app)
                    if not (a_txt.strip().startswith(tok.decode([ta]).strip()) and b_txt.strip().startswith(tok.decode([tb]).strip())):
                        opt_bad += 1
                    crows.append({
                        "i": i, "pre": pre, "ids": pre + app, "fo": int(B_["fo"][pb]),
                        "sp4": [idA, idB, ta, tb],
                    })
                nb = len(crows)
                Lm = max(len(cr["ids"]) for cr in crows)
                ids = torch.full((nb, Lm), pad_id, dtype=torch.long, device=dev)
                att = torch.zeros((nb, Lm), dtype=torch.long, device=dev)
                for r_, cr in enumerate(crows):
                    ids[r_, : len(cr["ids"])] = torch.as_tensor(cr["ids"], device=dev)
                    att[r_, : len(cr["ids"])] = 1
                b = Batch(["" for _ in crows], ids, att, att.sum(1))
                attn = b.attn.bool()
                cls = R2._position_classes(attn)
                ex = C.clean_top_tokens(lm, b, EK_TOP)
                plen = torch.as_tensor([len(cr["pre"]) for cr in crows], device=dev)
                app_mask = (torch.arange(Lm, device=dev)[None, :] >= plen[:, None]) & attn
                sp4 = torch.as_tensor([cr["sp4"] for cr in crows], dtype=torch.long, device=dev)
                exbs = ex_both_spared(ex, app_mask, sp4)
                fo = torch.as_tensor([cr["fo"] for cr in crows], device=dev)
                batches_o.append({
                    "bi": B_["bi"], "rows": crows, "b": b, "attn": attn, "cls": cls,
                    "ex": ex, "exbs": exbs, "app_mask": app_mask, "sp4": sp4, "fo": fo,
                })
            ch_orders.append(batches_o)

        ST[sn] = {
            "rows": rows, "feds": feds, "tgts": tgts, "foils": foils, "folds": folds,
            "MU": mu_s, "base_batches": base_batches, "ch_orders": ch_orders,
        }
        result["checks"][sn] = {"same_half": sh, "n_rows": len(rows), "option_token_not_prefix": opt_bad}
        ex0 = ch_orders[0][0]["rows"][0]
        result["examples"][sn] = tok.decode(ex0["ids"])
        result["rows_meta"][sn] = [
            {k: r[k] for k in ("idx", "row_id", "pair_id", "side", "fold", "person", "rel", "correct", "foil", "real_answer", "swapped")}
            for r in rows
        ]
    result["timing"]["prep"] = time.time() - t_prep
    log(f"prepared {len(streams_to_run)} streams ({n_pairs} pairs each) in {result['timing']['prep']:.1f}s")
    save()

    def run_written_stream(sn: str, arm: str) -> dict:
        S = ST[sn]
        n = len(S["rows"])
        sid = STREAM_IDS[sn]
        op = None if arm == "clean" else P53.L0_ARMS[arm]
        out = {"lt": [None] * n, "ln": [None] * n, "pred": [None] * n, "top_corr": [None] * n, "complete": True}
        st_ratios = []
        t0 = time.time()
        for B_ in S["base_batches"]:
            if time.time() - t_start > t_hard:
                out["complete"] = False
                break
            eds = []
            st = {"old": {}, "sum": {}, "cnt": {}} if op is not None else None
            if op is not None:
                sd = S2._jab_seed(0, sid * 10 + BAND_CODE[band_name], B_["bi"], OP_CODE[op])
                for l in layers:
                    eds.append((l, P53.make_edit53(ops, l, K_TOP, B_["attn"], B_["ex"], op, S["MU"][l], B_["cls"], B_["fo"], seed=sd, stats=st)))
            lg = lm.next_logits(B_["b"], edits=eds)[0].float()
            pred = lg.argmax(-1)
            for pb, i in enumerate(B_["bidx"]):
                tg, fl = S["tgts"][i], S["foils"][i]
                out["lt"][i] = float(lg[pb, tg])
                out["ln"][i] = float(lg[pb, fl])
                out["pred"][i] = int(pred[pb])
                out["top_corr"][i] = int(int(pred[pb]) == tg)
            if st is not None:
                vals = [float(np.mean(v)) for v in st["old"].values() if v]
                if vals:
                    st_ratios.append((float(np.mean(vals)), len(B_["bidx"])))
            del eds, lg
        out["removed"] = (sum(v * w for v, w in st_ratios) / sum(w for _, w in st_ratios)) if st_ratios else None
        out["secs"] = time.time() - t0
        return out

    def run_choice_stream(sn: str, arm: str) -> dict:
        S = ST[sn]
        n = len(S["rows"])
        sid = STREAM_IDS[sn]
        is_bs = arm.endswith("BS")
        base_arm = arm[:-2] if is_bs else arm
        op = None if arm == "clean" else P53.L0_ARMS[base_arm]
        out = {
            "lA": [[None, None] for _ in range(n)],
            "lB": [[None, None] for _ in range(n)],
            "pA": [[None, None] for _ in range(n)],
            "pB": [[None, None] for _ in range(n)],
            "top": [[None, None] for _ in range(n)],
            "complete": True,
        }
        st_ratios = []
        t0 = time.time()
        for o in (0, 1):
            for bb in S["ch_orders"][o]:
                if time.time() - t_start > t_hard:
                    out["complete"] = False
                    break
                eds = []
                st = {"old": {}, "sum": {}, "cnt": {}} if op is not None else None
                if op is not None:
                    ex_use = bb["exbs"] if is_bs else bb["ex"]
                    sd = S2._jab_seed(0, (sid + 10) * 10 + BAND_CODE[band_name], bb["bi"] + 500 * o, OP_CODE[op])
                    for l in layers:
                        eds.append((l, P53.make_edit53(ops, l, K_TOP, bb["attn"], ex_use, op, S["MU"][l], bb["cls"], bb["fo"], seed=sd, stats=st)))
                lg = lm.next_logits(bb["b"], edits=eds)[0].float()
                pr = lg.softmax(-1)
                top = lg.argmax(-1).tolist()
                for r_, cr in enumerate(bb["rows"]):
                    i = cr["i"]
                    out["lA"][i][o] = float(lg[r_, idA])
                    out["lB"][i][o] = float(lg[r_, idB])
                    out["pA"][i][o] = float(pr[r_, idA])
                    out["pB"][i][o] = float(pr[r_, idB])
                    out["top"][i][o] = int(top[r_])
                if st is not None:
                    vals = [float(np.mean(v)) for v in st["old"].values() if v]
                    if vals:
                        st_ratios.append((float(np.mean(vals)), len(bb["rows"])))
                del eds, lg, pr
        out["removed"] = (sum(v * w for v, w in st_ratios) / sum(w for _, w in st_ratios)) if st_ratios else None
        out["secs"] = time.time() - t0
        return out

    def quick_metrics(ch_out: dict, rows: list[dict]) -> tuple[float, float, float]:
        ms = [((a[0] - b[0]) + (b[1] - a[1])) for a, b in zip(ch_out["lA"], ch_out["lB"])]
        by_p: dict[str, dict[str, float]] = {}
        for r, m in zip(rows, ms):
            by_p.setdefault(r["pair_id"], {})[r["side"]] = m
        ds = [v["a"] + v["b"] for v in by_p.values() if "a" in v and "b" in v]
        pcs = [1 if (v["a"] > 0 and v["b"] > 0) else 0 for v in by_p.values() if "a" in v and "b" in v]
        D_val = sum(1 for x in ds if x > 0) / len(ds) if ds else float("nan")
        PC_val = sum(pcs) / len(pcs) if pcs else float("nan")
        masses = sorted(pa[o] + pb[o] for pa, pb in zip(ch_out["pA"], ch_out["pB"]) for o in (0, 1))
        med_m = masses[len(masses) // 2] if masses else float("nan")
        return D_val, PC_val, med_m

    for arm in arms:
        if time.time() - t_start > t_max:
            result["skipped"].append([arm, "t_max"])
            log(f"{arm} skipped (t_max)")
            continue
        t_a = time.time()
        rec = {"arm": arm, "band": None if arm == "clean" else band_name, "streams": {}}
        try:
            parts = []
            for sn in streams_to_run:
                srec = {}
                if not arm.endswith("BS"):
                    srec["W2"] = run_written_stream(sn, arm)
                srec["CH2"] = run_choice_stream(sn, arm)
                rec["streams"][sn] = srec
                Dv, PCv, mm = quick_metrics(srec["CH2"], ST[sn]["rows"])
                parts.append(f"{sn}:D={Dv:.3f}/PC={PCv:.3f}/m={mm:.2f}")
            rec["secs"] = time.time() - t_a
            result["conds"][arm] = rec
            result["timing"][arm] = rec["secs"]
            log(f"{arm:9s} ({rec['secs']:5.1f}s) | " + "  ".join(parts))
            save()
        except Exception as e:  # noqa: BLE001
            import traceback

            result["errors"][arm] = traceback.format_exc()[-3000:]
            log(f"{arm}: ERROR {type(e).__name__}: {str(e)[:300]}")
            save()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    result["done"] = True
    save()
    log(f"done {out_path}, wall {result['wall_s']/60:.2f} min, usd_est ${result['usd_est']:.2f}")
    return json.loads(json.dumps(result, default=lambda o: o.item() if hasattr(o, "item") else (o.tolist() if hasattr(o, "tolist") else str(o))))


MODAL_TIMEOUT_S = 3000
SMOKE_TIMEOUT_S = 900
STARTUP_TIMEOUT_S = 180
if modal is not None:
    app = modal.App(os.environ.get("LW600_APP61_STORIES", "lw600-r61-stories"))
    hf_vol = modal.Volume.from_name("jspace-hf-cache", create_if_missing=True)
    res_vol = modal.Volume.from_name("paperA-results", create_if_missing=True)
    image = (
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
        .add_local_file(str(_HERE.parent / "data" / ROWS_FILE), f"{ITEMS}/{ROWS_FILE}")
    )
    for _f in (
        "lesion_formats.py",
        "run34_probe.py",
        "run34b_probe.py",
        "run46_probe.py",
        "run48_probe.py",
        "run52_probe.py",
        "run52b_probe.py",
        "run53_probe.py",
    ):
        image = image.add_local_file(str(_HERE.parent / _f), f"{CODE}/{_f}")
    SECRETS = [modal.Secret.from_name("huggingface-secret")]
    _KW = dict(
        image=image, gpu="H100", volumes={"/cache": hf_vol, "/results": res_vol},
        secrets=SECRETS, startup_timeout=STARTUP_TIMEOUT_S, memory=98304, cpu=8, scaledown_window=2,
    )

    @app.function(timeout=SMOKE_TIMEOUT_S, **_KW)
    def run61_smoke(model_key: str, stage: str = "smoke", cfg_json: str = "{}") -> dict:
        return _run61(model_key, stage, json.loads(cfg_json or "{}"), hf_vol, res_vol)

    @app.function(timeout=MODAL_TIMEOUT_S, **_KW)
    def run61(model_key: str, stage: str = "run", cfg_json: str = "{}") -> dict:
        return _run61(model_key, stage, json.loads(cfg_json or "{}"), hf_vol, res_vol)
