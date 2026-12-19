"""lw600 Run 52c (Run 52b's code, restricted to the conditions 52b did not complete; addenda 1 and 2): written answers read from eight tokens, both models (Qwen3.6-27B, Gemma-3-27B-it). Pre-registration: LW600_prereg_run52b.md (binding).
One app lw600-r52b (env LW600_APP52C): functions run52b (production) and run52b_smoke (smoke); one container per call.

Reused by import, unchanged (Modal hidden while importing): run52_probe.py (-> run48_probe -> run46_probe -> run34b_probe -> run34_probe). Run 52's patched
_run34 source (run52_probe.patched_source(): the first-hop stream and the logging) is taken and a fixed list of exact text insertions is applied on top (each
must match exactly once, else the container refuses to run); the result is compiled into run34_probe's namespace as _run34_r52b. The insertions only ADD:
  (a) after every condition's step-0 pass (Run 52's, untouched: the same edit, seeds, batches and scoring, so "vals" and "pred" are Run 52's first-token values),
      seven more greedy steps for the same batch (NGEN = 8 new tokens in all). At step s >= 1 the sequence of every row is its prompt plus the s tokens written so
      far under the same arm; the arm's edit is applied at every real position of that extended sequence (make_edit34, the same builder, same band layers,
      same operator), with the exclusion list recomputed at that step as the clean model's ten likeliest next tokens at every position of the same extended
      sequence (a clean pass, jsp.exps.common.clean_top_tokens). This is the rule of the project's generation loop (run44_probe.run_set, which also recomputes the
      exclusion list each step). Position classes are recomputed on the extended batch (first token, last real token, the rest); the class means are the stream's
      own cross-fitted means from the prompts (the batch's fold is unchanged); the last class is the newest written token. The random control draws its directions
      with seed S2._jab_seed(0, stream*10 + band code, batch index + 1000 * step, op code): step 0 is Run 52's seed, later steps have their own.
      The batches are Run 52's batches (rows are not dropped when one writes an end token; the text is cut at the first end token afterwards).
  (b) a clean eight-token greedy generation of every row of every stream (no edit), the same loop without edits.
  (c) per condition and row: the eight token ids ("gen") and their decoded text cut at the first end-of-turn / end-of-text token ("gen_text"); per stream
      "gen_clean" and "gen_clean_text". End tokens: {tok.eos_token_id, jsp.tasks.eot_token_id(lm)} (run44's rule), saved in result["r52b"].
Results: /lw600/run34/<model>/<stage>_r52b/results.json on the volume paperA-results (tag _r52b is used by no other run). Analysis: run52b_analyze.py.
"""
from __future__ import annotations

import importlib.util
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


def _import_p52():
    p = f"{CODE}/run52_probe.py" if os.path.exists(f"{CODE}/run52_probe.py") else str(_HERE.parent / "run52_probe.py")
    real = sys.modules.get("modal")
    sys.modules["modal"] = None
    try:
        spec = importlib.util.spec_from_file_location("run52_probe_imp52b", p)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    finally:
        if real is not None:
            sys.modules["modal"] = real
        else:
            sys.modules.pop("modal", None)
    return mod


P52 = _import_p52()
P48, P46, P34B, P34 = P52.P48, P52.P46, P52.P34B, P52.P34
NGEN = 8
STREAMS52B = P52.STREAMS52
ARMS52B = P52.ARMS52
BANDS52B = P52.BANDS52
SMOKE_BANDS = {"qwen27": ("MID", "FULL"), "gemma27": ("LATE-W", "FULL")}  # first = Run 52's smoke band (reproduction), FULL = the widest band (timing)


# ----------------------------------------------------------------------------------------------- helpers injected into run34_probe's namespace
def _eos_ids(lm) -> set:
    from jsp import tasks as T

    return {int(lm.tok.eos_token_id), int(T.eot_token_id(lm))}


def _ext_batch(b0, gens, step: int, pad_id: int):
    """the batch of the same rows with the `step` tokens written so far appended after each row's last real token (right padding)"""
    import torch
    from jsp.lm import Batch

    nb, T0 = b0.ids.shape
    L = T0 + step
    dev = b0.ids.device
    ids = torch.full((nb, L), pad_id, dtype=torch.long, device=dev)
    att = torch.zeros((nb, L), dtype=torch.long, device=dev)
    lens = [int(x) for x in b0.lengths.tolist()]
    for j in range(nb):
        n0 = lens[j]
        ids[j, :n0] = b0.ids[j, :n0]
        ids[j, n0 : n0 + step] = torch.tensor(gens[j][:step], dtype=torch.long, device=dev)
        att[j, : n0 + step] = 1
    return Batch(["" for _ in range(nb)], ids, att, att.sum(1))


def _gen_edited(lm, ops, OLD, S2, Cm, B_, S, layers, op, K, EK, first, ngen, make_edit, seed_of):
    """tokens 2..ngen of the arm's greedy generation for one batch; first = the step-0 tokens (Run 52's pass). Returns [per row list of ngen ids]"""
    import torch

    pad_id = int(lm.tok.pad_token_id)
    gens = [[int(t)] for t in first]
    for step in range(1, ngen):
        b = _ext_batch(B_["b"], gens, step, pad_id)
        attn = b.attn.bool()
        cls = OLD._position_classes(attn)
        ex = Cm.clean_top_tokens(lm, b, EK)  # the clean model's ten likeliest next tokens at every position of this extended sequence
        sd = seed_of(step)
        eds = [(l, make_edit(ops, l, K, attn, ex, op, S["MU"][l], cls, B_["fo"], seed=sd, orth_against=OLD._orth_against)) for l in layers]
        lg = lm.next_logits(b, edits=eds)[0].float()
        nxt = lg.argmax(-1).tolist()
        for j in range(len(gens)):
            gens[j].append(int(nxt[j]))
        del b, eds, lg, ex
    return gens


def _gen_clean(lm, Cm, S, ngen):
    """clean greedy eight-token generation of every row of a stream (no edit); step 0 = the stream's clean pass"""
    n = S["n"]
    out = [None] * n
    pad_id = int(lm.tok.pad_token_id)
    for B_ in S["batches"]:
        gens = [[int(S["pred_clean"][i])] for i in B_["bidx"]]
        for step in range(1, ngen):
            b = _ext_batch(B_["b"], gens, step, pad_id)
            lg = lm.next_logits(b)[0].float()
            nxt = lg.argmax(-1).tolist()
            for j in range(len(gens)):
                gens[j].append(int(nxt[j]))
            del b, lg
        for j, i in enumerate(B_["bidx"]):
            out[i] = gens[j]
    return out


def _gen_text(lm, ids) -> str:
    eos = _eos_ids(lm)
    cut = []
    for t in ids:
        if int(t) in eos:
            break
        cut.append(int(t))
    return lm.tok.decode(cut, skip_special_tokens=True)


EDITS = [
    ("def _run34_r52(model_key: str, stage: str, cfg: dict, hf_vol, res_vol) -> dict:",
     "def _run34_r52b(model_key: str, stage: str, cfg: dict, hf_vol, res_vol) -> dict:"),
    ("            del eds, lg\n",
     "            _t_g = time.time()  # R52b: tokens 2..8 of this batch under the same arm\n"
     "            _gt = _R52B_GEN(lm, ops, OLD, S2, C, B_, S, layers, op, K, EK, [int(_x) for _x in pred.tolist()], NGEN52B, make_edit34,\n"
     "                            lambda _s: S2._jab_seed(0, STREAM_ID[stream] * 10 + BAND_CODE[band], B_[\"bi\"] + 1000 * _s, OP_CODE[op]))\n"
     "            rec.setdefault(\"gen\", [None] * S[\"n\"])\n"
     "            rec.setdefault(\"gen_text\", [None] * S[\"n\"])\n"
     "            for pos_in_b, i in enumerate(B_[\"bidx\"]):\n"
     "                rec[\"gen\"][i] = _gt[pos_in_b]\n"
     "                rec[\"gen_text\"][i] = _R52B_TEXT(lm, _gt[pos_in_b])\n"
     "            rec[\"gen_secs\"] = rec.get(\"gen_secs\", 0.0) + time.time() - _t_g\n"
     "            del eds, lg\n"),
    ('    result["seconds"]["streams"] = time.time() - t0\n',
     '    result["seconds"]["streams"] = time.time() - t0\n'
     '    _t_gc = time.time()  # R52b: clean eight-token generation of every row of every stream\n'
     '    for _sk, _SS in ST.items():\n'
     '        _gc = _R52B_CLEAN(lm, C, _SS, NGEN52B)\n'
     '        result["streams"][_sk]["gen_clean"] = [list(_x) if _x is not None else None for _x in _gc]\n'
     '        result["streams"][_sk]["gen_clean_text"] = [_R52B_TEXT(lm, _x) if _x is not None else None for _x in _gc]\n'
     '    result["seconds"]["gen_clean"] = time.time() - _t_gc\n'
     '    log(f"R52b clean eight-token generation of {sum(_SS[\'n\'] for _SS in ST.values())} rows ({result[\'seconds\'][\'gen_clean\']:.0f}s)")\n'
     '    save()\n'),
]


def patched_source() -> str:
    src = textwrap.dedent(P52.patched_source())
    for old, new in EDITS:
        c = src.count(old)
        if c != 1:
            raise RuntimeError(f"R52b source edit: anchor found {c} times (must be 1): {old[:90]!r}")
        src = src.replace(old, new)
    return src


def build_run52b():
    src = patched_source()
    d = P34.__dict__
    d["_R52_DET_CTX"] = P52._det_ctx
    d["_R52B_GEN"] = _gen_edited
    d["_R52B_CLEAN"] = _gen_clean
    d["_R52B_TEXT"] = _gen_text
    d["NGEN52B"] = NGEN
    code = compile(src, f"<run52b patched {P34.__file__}>", "exec")
    exec(code, d)
    return d["_run34_r52b"], src


C_BANDS = {"qwen27": ("HEAVY", "LATE-W", "FULL"), "gemma27": ("FULL",)}  # addendum 2: Qwen 28-59 first, then 40-59, then 24-59; Gemma 24-57


def run_order52b(model_key: str, bands=None) -> list:
    out = []
    for b in (bands or C_BANDS[model_key]):  # Run 52b's condition order inside each band
        out += P52.run_order52(model_key, (b,))
    return out


def _run52b(model_key: str, stage: str, cfg: dict, hf_vol, res_vol) -> dict:
    P52.install(model_key)
    P46.CUR["ex"] = None
    P48.CUR48["normchk"] = []
    fn, src = build_run52b()
    cfg = dict(cfg)
    cfg["det_probe"] = False
    cfg.setdefault("conds", run_order52b(model_key, SMOKE_BANDS[model_key] if stage == "smoke" else None))
    r = fn(model_key, stage, cfg, hf_vol, res_vol)
    r["lw600_run"] = "run52c"
    r["r52b"] = {"ngen": NGEN, "edits": len(EDITS), "bands": BANDS52B[model_key], "patched_source_sha": __import__("hashlib").sha256(src.encode()).hexdigest()}
    try:
        import torch

        r["peak_gpu_gb"] = torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else None
    except Exception:  # noqa: BLE001
        r["peak_gpu_gb"] = None
    return r


TIMEOUT_Q, TIMEOUT_G = 2110, 600  # run52c_calls.txt: worst case 2094 s (Qwen) and 586 s (Gemma), 2 x 90 s start-up, total <= $4.60
STARTUP_TIMEOUT_S = 90
if modal is not None:
    app = modal.App(os.environ.get("LW600_APP52C", "lw600-r52c"))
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
        .add_local_file(str(_HERE.parent / "run52_probe.py"), f"{CODE}/run52_probe.py")
    )
    SECRETS = [modal.Secret.from_name("huggingface-secret")]
    _KW = dict(image=image, gpu="H100", volumes={"/cache": hf_vol, "/results": res_vol}, secrets=SECRETS, startup_timeout=STARTUP_TIMEOUT_S,
               memory=98304, cpu=8, scaledown_window=2)

    @app.function(timeout=TIMEOUT_Q, **_KW)
    def run52c_qwen(model_key: str, stage: str, cfg_json: str = "{}") -> dict:
        """Run 52c production, Qwen: bands 28-59, 40-59, 24-59"""
        return _run52b(model_key, stage, json.loads(cfg_json or "{}"), hf_vol, res_vol)

    @app.function(timeout=TIMEOUT_G, **_KW)
    def run52c_gemma(model_key: str, stage: str, cfg_json: str = "{}") -> dict:
        """Run 52c production, Gemma: band 24-57"""
        return _run52b(model_key, stage, json.loads(cfg_json or "{}"), hf_vol, res_vol)
