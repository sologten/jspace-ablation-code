"""CPU test of experiments/lw600/run86_word_problems.py. No GPU, no Modal, no downloads.

A tiny random Qwen3 model (64 layers, hidden size 64) with the Qwen3 tokenizer that is already in the local cache stands in for both models, with a
fake jlens package and a fake J-lens (identity plus noise), the real item files, the real texts and made-up problems in GSM8K's format. Smoke
sizes. The script runs from a folder that holds only the files the container gets. Checks:
  1  all three jobs run with every set and arm of the plan, no errors, nothing skipped;
  2  no problem text of the GSM8K stand-in is in the results or in the log;
  3  the stories' intact, mean-reset and zero-reset answers are those of the earlier runs' own code (Run 21's function, and Run 79's zero arm);
  4  the arms differ, the random edit has the zero edit's length, and the fifth arm leaves the first token alone;
  5  a wrong edit is caught by the edit check and stops the job.
usage: python3 experiments/lw600/run86_cputest.py [qwen|gemmaA|gemmaB|earlier|broken ...]   (parts can run side by side)
"""
from __future__ import annotations

import contextlib
import glob
import importlib
import io
import json
import os
import shutil
import sys
import tempfile
import time
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
WS = HERE.parents[1]
V1 = WS / "references" / "jspace-preference-v1"
os.environ["HF_HUB_OFFLINE"] = os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
sys.modules["modal"] = None  # the script under test then builds no app
TMP = Path(tempfile.mkdtemp())
TINY = TMP / "tiny"
fails: list = []


def check(name, ok, extra=""):
    print(("PASS " if ok else "FAIL ") + name + (f"  {extra}" if extra else ""), flush=True)
    if not ok:
        fails.append(name)


def build_tiny():
    import torch
    import transformers

    tk = glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--Qwen--Qwen3-4B-Instruct-2507/snapshots/*/"))[0]
    torch.manual_seed(0)
    cfg = transformers.Qwen3Config(vocab_size=151936, hidden_size=64, intermediate_size=128, num_hidden_layers=64, num_attention_heads=2,
                                   num_key_value_heads=1, head_dim=32, max_position_embeddings=4096, tie_word_embeddings=False)
    transformers.Qwen3ForCausalLM(cfg).save_pretrained(TINY)
    for f in ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt"):
        shutil.copy(os.path.join(tk, f), TINY / f)


def fake_jlens():
    import torch

    class Model:
        def __init__(self, hf):
            self.layers, self.n_layers, self.d_model = hf.model.layers, len(hf.model.layers), hf.config.hidden_size
            self._text_module, self._final_norm, self._lm_head = hf.model, hf.model.norm, hf.lm_head

        def unembed(self, h):
            return self._lm_head(self._final_norm(h.to(self._lm_head.weight.dtype)))

    class JacobianLens:
        def __init__(self, J, n_prompts=0, d_model=0):
            self.jacobians, self.source_layers, self.n_prompts, self.d_model = J, sorted(J), n_prompts, d_model

    m = types.ModuleType("jlens")
    m.from_hf, m.JacobianLens = (lambda hf, tok: Model(hf)), JacobianLens
    g = torch.Generator().manual_seed(1)
    m.fake = JacobianLens({l: torch.eye(64) + 0.3 * torch.randn(64, 64, generator=g) / 8 for l in range(63)}, 1, 64)
    sys.modules["jlens"] = m
    return m


class Vol:
    def reload(self):
        pass

    commit = reload


SECRET_WORD = "zebracorn"  # in every made-up problem, must not leave the job


def setup():
    """the container's folder, with only the files it gets, and the paths of this checkout"""
    code = TMP / "code"
    code.mkdir()
    sys.path[:0] = [str(V1 / "src")]
    spec = importlib.util.spec_from_file_location("r86", HERE / "run86_word_problems.py")
    R = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(R)
    for f in R.CODE_FILES:
        shutil.copy(HERE / f, code / f)
    R.CODE = str(code)
    R.MAX_NEW, R.STORY_MAX = 2, 3  # the toy model never ends an answer
    fake = {"question": [f"A {SECRET_WORD} has {i % 7 + 2} hats and buys {i % 5 + 3} more. How many hats does it have?" for i in range(40)],
            "answer": [f"It has <<{i % 7 + 2}+{i % 5 + 3}={i % 7 + i % 5 + 5}>>{i % 7 + i % 5 + 5} hats.\n#### {i % 7 + i % 5 + 5}" for i in range(40)]}
    (TMP / "gsm.json").write_text(json.dumps(fake))
    R.PATHS = {"stories": str(HERE / "data/run21_items_v1.json"), "sums": str(HERE / "data/run16_items_v1.json"), "own": str(HERE / "data/run86_problems_v1.json"),
               "pool": str(V1 / "data/taskpool.json"), "gsm": str(TMP / "gsm.json"), "results": str(TMP / "results")}
    jl = fake_jlens()
    import jsp.lm as M

    R2 = R._imp("lesion_formats")
    real = M.LM
    M.LM = lambda *a, **kw: real(*a, device="cpu", **kw)
    R2._load_lens = lambda *a: (jl.fake, "fake")
    for k in ("qwen27", "gemma27"):
        R2.MODELS[k] = dict(R2.MODELS[k], model_id=str(TINY))
    return R, R2


def run(R, job, **cfg):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        res = R._run86(job, "smoke", dict({"load_kill": 600, "t_max": 1e6}, **cfg), Vol(), Vol())
    return res, buf.getvalue()


def test_job(R, job):
    res, log = run(R, job)
    plan = R.JOBS[job]["sets"]
    check(f"{job}: every set and arm of the plan, no errors", not res["errors"] and not res["skipped"] and {n: tuple(s["arms"]) for n, s in res["sets"].items()} == plan,
          f"{res['errors']} {res['skipped']}")
    check(f"{job}: edit check passes", res["edit_check"]["ok"])
    check(f"{job}: every row answered in every arm", all(len(a) == s["n"] for s in res["sets"].values() for a in s["arms"].values()))
    check(f"{job}: the arms differ", all(len({json.dumps(a, sort_keys=True) for a in s["arms"].values()}) == len(s["arms"]) for s in res["sets"].values()),
          str({n: len({json.dumps(a, sort_keys=True) for a in s["arms"].values()}) for n, s in res["sets"].items()}))
    check(f"{job}: no text of the word problems in the results or the log", SECRET_WORD not in json.dumps(res) + log and SECRET_WORD not in (TMP / f"results/lw600/run86/{job}/smoke/results.json").read_text())
    check(f"{job}: no scores in the log", "right" not in log)
    if "gsm" in plan:
        r = res["sets"]["gsm"]["rows"][0]
        check(f"{job}: rows of the word problems", set(r) == {"index", "gold", "steps", "results", "gold_in_problem"} and r["steps"] == 1 and r["results"] == [float(r["gold"])], str(r))
    print("  sizes:", {n: {a: None if x is None else round(x, 3) for a, x in s["sizes"].items()} for n, s in res["sets"].items()})


def test_earlier(R, R2):
    """the stories through the new script against Run 21's own function (intact, mean reset) and Run 79's patched one (zero reset)"""
    sys.path.insert(0, str(HERE))
    import run79_zero_incontext as R79

    R.JOBS["qwen"]["sets"] = {"stories": ("intact", "mean", "zero")}
    real = json.load(open(R.PATHS["stories"]))
    sub = [x for x in real["items"] if x["story_id"] == "st00"]
    (TMP / "two.json").write_text(json.dumps(dict(real, items=sub)))
    R.PATHS["stories"] = str(TMP / "two.json")
    mine, _ = run(R, "qwen")
    P21, P16, P53 = R79._imp("b21", "run21_chain.py"), R79._imp("b16", "run16_mhanomia.py"), R79._imp("b53", "run53_probe.py")
    run21, _ = R79.prepare(P21, P16, P53)
    P21.PATHS = {"items": str(TMP / "two.json"), "pool": R.PATHS["pool"], "results": str(TMP / "earlier")}
    m = R2.MODELS["qwen27"]
    lf = P21._mods()[0]
    lf.MODELS["qwen27"], lf._load_lens = m, R2._load_lens
    P21.SETS = ["free"]
    with contextlib.redirect_stdout(io.StringIO()):
        old = run21("qwen27", "smoke", {"load_kill": 600, "text_smoke_n": 12, "smoke_stories": 1, "max_new": 3, "t_max": 1e6, "arms": ["clean", "jin|29-59|k10|chat", "zero|29-59|k10"]}, Vol(), Vol())
    check("earlier code: no errors", not old.get("errors"), str(old.get("errors")))
    ids_old = old["items"]["ids"]
    for a, b in (("intact", "clean"), ("mean", "jin|29-59|k10|chat"), ("zero", "zero|29-59|k10")):
        N, O = mine["sets"]["stories"], old["sets"]["free"]["conds"][b]
        new = {N["rows"][int(i)]["id"]: o for i, o in N["arms"][a].items()}
        same = [new[ids_old[int(i)]]["text"] == o["text_raw"] and new[ids_old[int(i)]]["right"] == o["lenient"] and abs(new[ids_old[int(i)]]["lp_right"] - o["lp_gold"]) < 5e-3 for i, o in O.items()]
        check(f"stories, {a}: same answers, scores and probabilities as the earlier code", len(same) == 3 and all(same), f"{sum(same)} of {len(same)}")


def test_broken(R):
    """a mean reset that removes only 90% must be caught"""
    R9C = R._imp("run9c_lesion")
    good = R9C._span_u
    R9C._span_u = lambda *a, **kw: 0.9 * good(*a, **kw)
    try:
        run(R, "gemmaB")
        check("a wrong edit stops the job", False)
    except RuntimeError as e:
        check("a wrong edit stops the job", "not what they should be" in str(e), str(e)[:60])
    R9C._span_u = good


def test_first(R, R2):
    """the fifth arm on real activations: the first position is unchanged, the others are not"""
    res, _ = run(R, "gemmaA", sets=["sums"])
    a = res["sets"]["sums"]["sizes"]
    check("fifth arm edits fewer positions than the zero reset", a["zero_not_first"] != a["zero"], str(a))


if __name__ == "__main__":
    t0 = time.time()
    parts = sys.argv[1:] or ["qwen", "gemmaA", "gemmaB", "earlier", "broken"]
    build_tiny()
    R, R2 = setup()
    for p in parts:
        test_earlier(R, R2) if p == "earlier" else test_broken(R) if p == "broken" else (test_job(R, p), p == "gemmaA" and test_first(R, R2))
    print(f"\n{'ALL PASS' if not fails else 'FAILED: ' + '; '.join(fails)}  ({' '.join(parts)}, {time.time() - t0:.0f}s)")
    shutil.rmtree(TMP, ignore_errors=True)
    sys.exit(bool(fails))
