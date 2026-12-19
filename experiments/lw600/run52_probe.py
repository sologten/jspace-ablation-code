"""lw600 Run 52: the first hop under the paper's ablation, beside the two-step and second-hop streams of Runs 46 (Qwen3.6-27B) and 48
(Gemma-3-27B-it). Pre-registration: LW600_prereg_run52.md (binding). One app lw600-r52 (env LW600_APP52) serves both models: functions run52
(production) and run52_smoke (smoke); one container per call.

Reused by import, unchanged (Modal hidden while importing): run48_probe.py -> run46_probe.py -> run34b_probe.py -> run34_probe.py.
  Qwen  (qwen27):  run46_probe.install()  (Run 34b's edit, Run 46's bands and seed codes, the clean-pass coverage observer)
  Gemma (gemma27): run48_probe.install()  (the same, then Gemma's bands 24-57, seed codes, rank layers, the norm check)
The third stream. Run 34's _run34 is a single function whose streams are fixed inside it, so the function's own source (inspect.getsource of
the imported run34_probe._run34) is taken and a fixed list of exact text insertions is applied (each must match exactly once, else the
container refuses to run); the result is compiled into run34_probe's own namespace (so every module global it reads, BANDS, ALL_L, RANK_L,
STREAM_ID, BAND_CODE, OP_CODE, make_edit34, op_of, rank_observer, is the one install() set, exactly as for _run34). The insertions only ADD:
  (a) for every kept two-step item that gets a matched one-step row (Run 34's rule: the prompt is in run22_items_v1.json with a hop2_prompt_b
      and the same answer), its first-hop row: fed, target = OLD._cloze_fixed(lm, x["bridge_cloze"], x["bridge"]) (the harness's cloze rule,
      first token), with x the Run 22 item found by the two-step prompt (the same lookup as hop2_prompt_b); rows logged with the prompt, fed
      text, target token and string;
  (b) the stream "hop1" = prep_stream("hop1", fed texts, kept index per row, targets), built after the two existing streams (its own batches,
      its own cross-fitted class means from its own prompts, its own clean pass); clean_ok and the clean greedy token recorded per row;
  (c) STREAM_ID["hop1"] = 4 (its own rand_raw seed codes: 40 + band code; two = 10 + code, one = 30 + code);
  (d) logging only: per condition the greedy next token of every row ("pred", decoded "pred_str"), per stream the clean greedy token ("pred_clean").
Nothing the two existing streams compute is changed; run52_cputest.py checks on tiny models that both equal an unpatched Run 46 / Run 48 item by
item, and the analysis checks the production values against Runs 46 and 48 item by item (the pre-registered mechanical check).
Arms on each band and stream: L0 zero, rand_raw, L0 mean (Run 34b's ops raw_zero, rand_raw, raw_mean). Bands: Qwen EARLY-O 24-39, MID 40-47,
EM 24-47, LATE-P 48-59, LATE-W 40-59, HEAVY 28-59, FULL 24-59; Gemma EARLY 24-38, EM 24-46, LATE-W 39-57, LATE-P 47-57, FULL 24-57.
Order per band: two, one, hop1 (each L0 zero, rand_raw, L0 mean). Smoke: Qwen MID, Gemma LATE-W (bands of Runs 46 / 48's smokes, so the
smoke's two existing streams can be compared with those smokes item by item), smoke_n 16 as there.
Results: /lw600/run34/<model>/<stage>_r52/results.json on the volume paperA-results (Run 34's path rule; no other run uses the tag _r52).
Analysis: run52_analyze.py.
"""
from __future__ import annotations

import importlib.util
import inspect
import json
import os
import sys
import textwrap
from pathlib import Path

try:
    import modal
except ImportError:
    modal = None

_HERE = Path(__file__).resolve()
WS = _HERE.parents[2] if len(_HERE.parents) >= 3 else _HERE.parent
V1 = WS / "references" / "jspace-preference-v1"
CODE = "/root/lw600_code"


def _import_p48():
    p = f"{CODE}/run48_probe.py" if os.path.exists(f"{CODE}/run48_probe.py") else str(_HERE.parent / "run48_probe.py")
    real = sys.modules.get("modal")
    sys.modules["modal"] = None
    try:
        spec = importlib.util.spec_from_file_location("run48_probe_imp52", p)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    finally:
        if real is not None:
            sys.modules["modal"] = real
        else:
            sys.modules.pop("modal", None)
    return mod


P48 = _import_p48()
P46 = P48.P46
P34B = P48.P34B
P34 = P48.P34
HOP1_STREAM_ID = 4
STREAMS52 = ("two", "one", "hop1")
ARMS52 = [("L0", "zero"), ("rand_raw", "zero"), ("L0", "mean")]
BANDS52 = {"qwen27": {"EARLY-O": (24, 39), "MID": (40, 47), "EM": (24, 47), "LATE-P": (48, 59), "LATE-W": (40, 59), "HEAVY": (28, 59),
                      "FULL": (24, 59)},
           "gemma27": {"EARLY": (24, 38), "EM": (24, 46), "LATE-W": (39, 57), "LATE-P": (47, 57), "FULL": (24, 57)}}
SMOKE_BANDS = {"qwen27": ("MID",), "gemma27": ("LATE-W",)}
STATE: dict = {"model": None}

# exact insertions into the source of run34_probe._run34: (anchor text, replacement); every anchor must occur exactly once
EDITS = [
    ("def _run34(model_key: str, stage: str, cfg: dict, hf_vol, res_vol) -> dict:",
     "def _run34_r52(model_key: str, stage: str, cfg: dict, hf_vol, res_vol) -> dict:"),
    ("    one_rows = []  # kept index per one-step row\n",
     "    one_rows = []  # kept index per one-step row\n"
     "    hop1_rows = []  # R52: kept index per first-hop row\n"),
    ('        it["one"] = None\n',
     '        it["one"] = None\n'
     '        it["hop1"] = None  # R52\n'),
    ("            one_rows.append(i)\n",
     "            one_rows.append(i)\n"
     "            if x.get(\"bridge_cloze\") and x.get(\"bridge\"):  # R52: the first hop, found by the same prompt lookup\n"
     "                fedh, tidh = OLD._cloze_fixed(lm, x[\"bridge_cloze\"], x[\"bridge\"])\n"
     "                it[\"hop1\"] = {\"prompt\": x[\"bridge_cloze\"], \"bridge\": x[\"bridge\"], \"id22\": x.get(\"id\"), \"fed\": fedh, \"target\": int(tidh),\n"
     "                             \"target_str\": tok.decode([int(tidh)])}\n"
     "                hop1_rows.append(i)\n"
     "            else:\n"
     "                it[\"hop1_skip\"] = \"no bridge_cloze or bridge in the Run 22 item\"\n"),
    ('"one": it["one"], "one_skip": it.get("one_skip"),',
     '"one": it["one"], "one_skip": it.get("one_skip"), "hop1": it.get("hop1"), "hop1_skip": it.get("hop1_skip"),'),
    ('                "rank_clean": rank_clean, "sizes": [len(x["bidx"]) for x in batches]}',
     '                "rank_clean": rank_clean, "sizes": [len(x["bidx"]) for x in batches], "pred_clean": pred_clean}'),
    ('                              "rank_clean": v["rank_clean"]} for k_, v in ST.items()}',
     '                              "rank_clean": v["rank_clean"], "pred_clean": v.get("pred_clean")} for k_, v in ST.items()}'),
    ('        result["items"][j]["one"]["clean_ok"] = ST["one"]["clean_ok"][i]\n',
     '        result["items"][j]["one"]["clean_ok"] = ST["one"]["clean_ok"][i]\n'
     '    ST["hop1"] = prep_stream("hop1", [kept[i]["hop1"]["fed"] for i in hop1_rows], hop1_rows, [kept[i]["hop1"]["target"] for i in hop1_rows])  # R52\n'
     '    for i, j in enumerate(hop1_rows):  # R52\n'
     '        kept[j]["hop1"]["clean_ok"] = ST["hop1"]["clean_ok"][i]\n'
     '        kept[j]["hop1"]["clean_pred"] = int(ST["hop1"]["pred_clean"][i])\n'
     '        kept[j]["hop1"]["clean_pred_str"] = tok.decode([int(ST["hop1"]["pred_clean"][i])])\n'
     '    log(f"R52 first-hop stream: {len(hop1_rows)} rows (of {len(one_rows)} matched one-step rows), clean-correct {sum(ST[\'hop1\'][\'clean_ok\'])}")\n'),
    ('                rec["vals"][i] = int(int(pred[pos_in_b]) == int(S["tgt"][i]))\n',
     '                rec["vals"][i] = int(int(pred[pos_in_b]) == int(S["tgt"][i]))\n'
     '                rec.setdefault("pred", [None] * S["n"])[i] = int(pred[pos_in_b])  # R52: logging only\n'
     '                rec.setdefault("pred_str", [None] * S["n"])[i] = tok.decode([int(pred[pos_in_b])])  # R52: logging only\n'),
    # (e) addendum 1, comparison only: with cfg det_probe (set for the Gemma production call), the two-step clean pass is run a second time on the
    #     same batches with the same rank observers, after all three streams are built and before any condition; the second pass's greedy tokens
    #     and clean ranks are compared with the first pass's and only the comparison is stored (result["r52_det"]); torch's CPU and CUDA RNG
    #     states are saved before and restored after; nothing of ST is written.
    ('    result["seconds"]["streams"] = time.time() - t0\n',
     '    result["seconds"]["streams"] = time.time() - t0\n'
     '    if cfg.get("det_probe"):  # R52 addendum 1: second clean pass of the two-step stream, comparison only\n'
     '        _t_det = time.time()\n'
     '        _rng_cpu = torch.get_rng_state()\n'
     '        _rng_cuda = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None\n'
     '        _set_ex, _fin_det = _R52_DET_CTX()  # Run 46 coverage observer: exclusion list per batch; restored afterwards with Run 48 norm-check log\n'
     '        try:\n'
     '            _S2 = ST["two"]\n'
     '            _p2 = [None] * _S2["n"]\n'
     '            _r2 = {}\n'
     '            for _B in _S2["batches"]:\n'
     '                _set_ex(_B["ex"])  # the exclusion list prep_stream computed for this batch (what CUR["ex"] held during the first pass)\n'
     '                _rk = {"layers": set(l for ls in RANK_L.values() for l in ls), "last": _B["b"].last, "forms": {"A": _B["FA"], "B": _B["FB"]}, "out": {}}\n'
     '                _lg = lm.next_logits(_B["b"], edits=[(l, rank_observer(ops, l, _rk)) for l in sorted(_rk["layers"])])[0].float()\n'
     '                for _pb, _i in enumerate(_B["bidx"]):\n'
     '                    _p2[_i] = int(_lg[_pb].argmax(-1))\n'
     '                for (_key, _l), _v in _rk["out"].items():\n'
     '                    _r2.setdefault(_key, {}).setdefault(str(_l), [None] * _S2["n"])\n'
     '                    for _pb, _i in enumerate(_B["bidx"]):\n'
     '                        _r2[_key][str(_l)][_i] = int(_v[_pb]) if int(_v[_pb]) > 0 else None\n'
     '                del _lg\n'
     '            _r1 = _S2["rank_clean"]\n'
     '            _pd = [i for i in range(_S2["n"]) if _p2[i] != _S2["pred_clean"][i]]\n'
     '            _rd_cells = [(k, l, i) for k in sorted(set(_r1) | set(_r2)) for l in sorted(set(_r1.get(k, {})) | set(_r2.get(k, {}))) for i in range(_S2["n"])\n'
     '                         if (_r1.get(k, {}).get(l) or [None] * _S2["n"])[i] != (_r2.get(k, {}).get(l) or [None] * _S2["n"])[i]]\n'
     '            _rd = sorted(set(i for _, _, i in _rd_cells))\n'
     '            _ok2 = [int(_p2[i] == _S2["tgt"][i]) for i in range(_S2["n"])]\n'
     '            result["r52_det"] = {"n": _S2["n"], "pred_agree": not _pd, "ranks_agree": not _rd, "agree": not _pd and not _rd, "items_pred_differ": _pd,\n'
     '                                 "items_rank_differ": _rd, "items_any_differ": sorted(set(_pd) | set(_rd)), "rank_cells_differ": len(_rd_cells),\n'
     '                                 "rank_cells_differ_first": [list(x) for x in _rd_cells[:50]], "clean_ok_1": sum(_S2["clean_ok"]), "clean_ok_2": sum(_ok2),\n'
     '                                 "pred2": _p2, "rank_keys_layers": {k: sorted(v) for k, v in _r2.items()}, "seconds": time.time() - _t_det}\n'
     '        except Exception as _e:  # noqa: BLE001\n'
     '            result["r52_det"] = {"error": repr(_e)[:500]}\n'
     '        _fin_det()\n'
     '        torch.set_rng_state(_rng_cpu)\n'
     '        if _rng_cuda is not None:\n'
     '            torch.cuda.set_rng_state_all(_rng_cuda)\n'
     '        log(f"R52 determinism probe (two-step clean pass twice, same batches): "\n'
     '            f"{ {k: v for k, v in result[\'r52_det\'].items() if k not in (\'pred2\', \'rank_cells_differ_first\', \'rank_keys_layers\')} }")\n'),
]


def patched_source(src: str | None = None) -> str:
    src = textwrap.dedent(src if src is not None else inspect.getsource(P34._run34))
    for old, new in EDITS:
        c = src.count(old)
        if c != 1:
            raise RuntimeError(f"R52 source edit: anchor found {c} times (must be 1): {old[:90]!r}")
        src = src.replace(old, new)
    return src


def _det_ctx():
    """for addendum 1's determinism probe (edit (e)): set_ex(ex) puts a batch's exclusion list where Run 46's coverage observer reads it (P46.CUR);
    fin() puts back the value CUR["ex"] had before the probe and drops the norm-check entries the probe's pass appended (Gemma, P48.CUR48), so the
    run's own logs are as without the probe"""
    ex0 = P46.CUR["ex"]
    nc = P48.CUR48["normchk"]
    n0 = len(nc)

    def set_ex(ex):
        P46.CUR["ex"] = ex

    def fin():
        P46.CUR["ex"] = ex0
        del nc[n0:]

    return set_ex, fin


def build_run52():
    """compile the patched _run34 into run34_probe's namespace (its globals are run34_probe's) and return it"""
    src = patched_source()
    P34.__dict__["_R52_DET_CTX"] = _det_ctx
    code = compile(src, f"<run52 patched {P34.__file__}>", "exec")
    exec(code, P34.__dict__)
    return P34.__dict__["_run34_r52"], src


def run_order52(model_key: str, bands=None) -> list:
    out = []
    for band in (bands or tuple(BANDS52[model_key])):
        for stream in STREAMS52:
            out += [P34.cond_name(stream, band, a, t) for a, t in ARMS52]
    return out


def install(model_key: str) -> None:
    if model_key not in BANDS52:
        raise ValueError(f"Run 52 is for {sorted(BANDS52)}")
    if STATE["model"] not in (None, model_key):
        raise RuntimeError(f"this process already installed {STATE['model']}; one model per container")
    if model_key == "qwen27":
        P46.install()
    else:
        P48.install()
    P34.STREAM_ID["hop1"] = HOP1_STREAM_ID
    for b, (lo, hi) in BANDS52[model_key].items():
        if P34.BANDS.get(b) != list(range(lo, hi + 1)):
            raise RuntimeError(f"band {b} is {P34.BANDS.get(b)}, not {lo}-{hi}")
    STATE["model"] = model_key


def _run52(model_key: str, stage: str, cfg: dict, hf_vol, res_vol) -> dict:
    install(model_key)
    P46.CUR["ex"] = None
    P48.CUR48["normchk"] = []
    fn, src = build_run52()
    cfg = dict(cfg)
    cfg.setdefault("det_probe", model_key == "gemma27" and stage == "run")  # addendum 1: the Gemma production call runs the determinism probe
    cfg.setdefault("conds", run_order52(model_key, SMOKE_BANDS[model_key] if stage == "smoke" else None))
    r = fn(model_key, stage, cfg, hf_vol, res_vol)
    r["lw600_run"] = "run52"
    r["r52"] = {"patched_source": src, "edits": len(EDITS), "hop1_stream_id": HOP1_STREAM_ID, "bands": BANDS52[model_key]}
    if model_key == "gemma27":
        nc = P48.CUR48["normchk"]
        r["normchk"] = {"entries": nc, "max_rel": max((x["max_rel"] for x in nc), default=None), "n": len(nc)}
    try:
        import torch

        r["peak_gpu_gb"] = torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else None
    except Exception:  # noqa: BLE001
        r["peak_gpu_gb"] = None
    return r


MODAL_TIMEOUT_S = 520
SMOKE_TIMEOUT_S = 200
STARTUP_TIMEOUT_S = 90
if modal is not None:
    app = modal.App(os.environ.get("LW600_APP52", "lw600-r52"))
    hf_vol = modal.Volume.from_name("jspace-hf-cache", create_if_missing=True)
    res_vol = modal.Volume.from_name("paperA-results", create_if_missing=True)
    PATHS34 = P34.PATHS34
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
        .add_local_file(str(V1 / "src" / "jsp" / "data" / "lens-eval-multihop.json"), PATHS34["mh"])
        .add_local_file(str(V1 / "src" / "jsp" / "data" / "probe-swap.json"), PATHS34["ps"])
        .add_local_file(str(WS / P34.OLD_REL), PATHS34["old"])
        .add_local_file(str(WS / P34.OLD_RES_REL), PATHS34["old_res"])
        .add_local_file(str(WS / P34.ITEMS22_REL), PATHS34["items22"])
        .add_local_file(str(_HERE.parent / "run34_probe.py"), f"{CODE}/run34_probe.py")
        .add_local_file(str(_HERE.parent / "run34b_probe.py"), f"{CODE}/run34b_probe.py")
        .add_local_file(str(_HERE.parent / "run46_probe.py"), f"{CODE}/run46_probe.py")
        .add_local_file(str(_HERE.parent / "run48_probe.py"), f"{CODE}/run48_probe.py")
    )
    SECRETS = [modal.Secret.from_name("huggingface-secret")]
    _KW = dict(image=image, gpu="H100", volumes={"/cache": hf_vol, "/results": res_vol}, secrets=SECRETS, startup_timeout=STARTUP_TIMEOUT_S,
               memory=98304, cpu=8, scaledown_window=2)

    @app.function(timeout=MODAL_TIMEOUT_S, **_KW)
    def run52(model_key: str, stage: str, cfg_json: str = "{}") -> dict:
        """Run 52 production: two-step, second-hop and first-hop streams, L0 zero / rand_raw / L0 mean on the model's bands"""
        return _run52(model_key, stage, json.loads(cfg_json or "{}"), hf_vol, res_vol)

    @app.function(timeout=SMOKE_TIMEOUT_S, **_KW)
    def run52_smoke(model_key: str, stage: str, cfg_json: str = "{}") -> dict:
        """Run 52 smoke: the same code on the first smoke_n candidates and one band"""
        return _run52(model_key, stage, json.loads(cfg_json or "{}"), hf_vol, res_vol)
