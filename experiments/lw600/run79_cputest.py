"""CPU test of experiments/lw600/run79_zero_incontext.py. No GPU, no Modal, no downloads.

A tiny random Qwen3 model (64 layers, hidden size 64) with the Qwen3 tokenizer that is already in the local cache, a fake jlens package and a
fake J-lens (identity plus noise), the real item files and the real texts, smoke sizes (3 stories, 4 sums, 24 texts). Checks:
  1  the job runs both sets with all four arms, no errors, the model and the lens are built once;
  2  the replacements change nothing else: the intact and mean-reset arms of the untouched base functions give the same outputs;
  3  the zero arm is the mean-reset arm with every mean set to zero (whole readouts, not single edits);
  4  the random arm differs from the zero arm, its edits have the zero edit's length on the same activations (edit_check);
  5  a wrong zero edit is caught by edit_check and stops the job.
usage: python3 experiments/lw600/run79_cputest.py [--tmp DIR]
"""
from __future__ import annotations

import glob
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
sys.path[:0] = [str(V1 / "src"), str(HERE)]
os.environ["HF_HUB_OFFLINE"] = os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
sys.modules["modal"] = None  # the script under test then builds no app
TMP = Path(sys.argv[sys.argv.index("--tmp") + 1] if "--tmp" in sys.argv else tempfile.mkdtemp())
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


def outputs(res: dict, arm: str) -> dict:
    """everything an arm wrote or picked, without times"""
    if "conds" in res:  # Run 16
        return {sn: {i: {k: v for k, v in o.items() if k not in ("hg", "hb")} for i, o in d.items()} for sn, d in res["conds"][arm].items() if isinstance(d, dict)}
    return {sn: S["conds"][arm] for sn, S in res["sets"].items()}


def main():
    import torch

    t0 = time.time()
    if not TINY.exists():
        build_tiny()
    jl = fake_jlens()
    import jsp.lens as L
    import jsp.lm as M

    import lesion_formats as R2
    import run79_zero_incontext as R79

    n_built = {"lm": 0, "lens": 0}
    real_lm, real_ops = M.LM, L.LensOps

    def lm_(*a, **kw):
        n_built["lm"] += 1
        return real_lm(*a, device="cpu", **kw)

    def lens_(*a):
        n_built["lens"] += 1
        return jl.fake, "fake"

    def fresh():
        M.LM, L.LensOps, R2._load_lens = lm_, real_ops, lens_

    R2.MODELS["qwen27"] = dict(R2.MODELS["qwen27"], model_id=str(TINY))
    imp = R79._imp

    def imp_local(name, fname):  # the container's paths -> this checkout and TMP
        m = imp(name, fname)
        if fname == "run21_chain.py":
            m.PATHS = {"items": str(HERE / "data/run21_items_v1.json"), "pool": str(V1 / "data/taskpool.json"), "results": str(TMP / "results")}
        if fname == "run16_mhanomia.py":
            m.ITEMS_PATH = str(HERE / "data/run16_items_v1.json")
            m.Path = lambda p: Path(TMP / "results") if str(p) == "/results" else Path(p)
        return m

    R79._imp = imp_local
    cfg = {"load_kill": 600, "stories": {"tag": "_cpu", "max_new": 4, "t_max": 1e6},
           "sums": {"tag": "_cpu", "tasks": ["arith"], "pool_path": str(V1 / "data/taskpool.json"), "t_max": 1e6}}

    fresh()
    res = R79._run79("smoke", cfg, Vol(), Vol())
    st, su = res["stories"], res["sums"]
    print(json.dumps(res["edit_check"], indent=1))
    A21, A16 = ["clean", "jin|29-59|k10|chat", "zero|29-59|k10", "rand|29-59|k10"], ["clean", "jin|29-59", "zero|29-59|k10", "rand|29-59|k10"]
    check("no errors, nothing skipped", not res["errors"] and not st.get("errors") and not su.get("errors") and not st["skipped"] and not su["skipped"],
          f"{res['errors']} {st.get('errors')} {su.get('errors')}")
    check("model and lens built once for both sets", n_built == {"lm": 1, "lens": 1}, str(n_built))
    check("stories: four arms on both readouts", st["arms"] == A21 and all(list(st["sets"][s]["conds"]) == A21 for s in ("ab", "free")))
    check("stories: every row answered", all(len(st["sets"]["free"]["conds"][a]) == 9 and len(st["sets"]["ab"]["conds"][a]) == 18 for a in A21))
    check("sums: four arms, only sums", su["arms"] == A16 and list(su["conds"]) == A16 and all(len(su["conds"][a]["prod"]) == 4 for a in A16)
          and {c["task"] for c in su["candidates"]} == {"arith"}, str([(a, list(su["conds"].get(a, {}))) for a in A16]))
    check("results files saved under run79", (TMP / "results/lw600/run79/stories/qwen27/smoke_cpu/results.json").exists()
          and (TMP / "results/lw600/run79/sums/qwen27/smoke_cpu/results.json").exists() and not (TMP / "results/lw600/run21").exists())
    check("edit_check passes", res["edit_check"]["ok"])
    check("the arms differ", len({json.dumps(outputs(st, a), sort_keys=True) for a in A21}) == 4)
    print("edit sizes, stories:", st["removed"], "\nedit sizes, sums:", su["removed"])

    # 2: the untouched base functions, same arms
    fresh()
    P21, P16 = R79._imp("base21", "run21_chain.py"), R79._imp("base16", "run16_mhanomia.py")
    P21.PATHS["results"] = str(TMP / "base")
    P16.Path = lambda p: Path(TMP / "base") if str(p) == "/results" else Path(p)
    b21 = P21._run21("qwen27", "smoke", dict(cfg["stories"], arms=A21[:2]), Vol(), Vol())
    check("stories: intact and mean reset as the untouched Run 21 code", all(outputs(st, a) == outputs(b21, a) for a in A21[:2]))
    P16.ONE_SETS, P16.GEN_SETS = [], []
    data = json.load(open(P16.ITEMS_PATH))  # Run 16 itself, on a file with only the sums (it has no task filter)
    data["items"], data["fictional"] = [[x for x in data[k] if x["task"] == "arith"] for k in ("items", "fictional")]
    (TMP / "arith.json").write_text(json.dumps(data))
    P16.ITEMS_PATH = str(TMP / "arith.json")
    fresh()
    b16 = P16._run16("qwen27", "smoke", dict(cfg["sums"], arms=A16[:2]), Vol(), Vol())
    check("sums: intact and mean reset as the untouched Run 16 code", all(outputs(su, a) == outputs(b16, a) for a in A16[:2]))

    # 3: the base functions' own mean-reset arm with every mean set to zero
    P21, P16, P53 = R79._imp("z21", "run21_chain.py"), R79._imp("z16", "run16_mhanomia.py"), R79._imp("z53", "run53_probe.py")
    P21.PATHS["results"] = str(TMP / "zeroed")
    P16.Path = lambda p: Path(TMP / "zeroed") if str(p) == "/results" else Path(p)
    P16.ITEMS_PATH = str(TMP / "arith.json")
    zero = ".expand(2, 3, D).contiguous() for l, v in "
    z21 = R79.patched(P21, "_run21", [(zero + "m_.items()}", ".mul(0)" + zero + "m_.items()}")])
    P16.ONE_SETS, P16.GEN_SETS = [], []
    z16 = R79.patched(P16, "_run16", [(zero + "MU_t.items()}", ".mul(0)" + zero + "MU_t.items()}")])

    def close(x, y):
        """same words and tokens; numbers equal up to rounding"""
        if isinstance(x, dict):
            return x.keys() == y.keys() and all(close(x[k], y[k]) for k in x)
        return abs(x - y) < 2e-2 if isinstance(x, float) and isinstance(y, float) else x == y

    fresh()
    r21 = z21("qwen27", "smoke", dict(cfg["stories"], arms=A21[1:2]), Vol(), Vol())
    check("stories: zero arm = mean reset with zero means", close(outputs(r21, A21[1]), outputs(st, A21[2])))
    fresh()
    r16 = z16("qwen27", "smoke", dict(cfg["sums"], arms=A16[:2]), Vol(), Vol())
    check("sums: zero arm = mean reset with zero means", close(outputs(r16, A16[1])["prod"], outputs(su, A16[2])["prod"]))
    s_z = {a: r["removed"][x][k] for a, r, x, k in (("stories", r21, A21[1], "free"), ("sums", r16, A16[1], "prod"))}
    check("same edit size", abs(s_z["stories"] - st["removed"][A21[2]]["free"]) < 1e-4 and abs(s_z["sums"] - su["removed"][A16[2]]["prod"]) < 1e-4, str(s_z))

    # 5: an edit that removes only 90% of the J-part must be caught
    fresh()
    broken = R79._imp("brk53", "run53_probe.py")
    good = broken.make_edit53

    def weak(ops, l, k, mask, ex, op, *a, **kw):
        fn = good(ops, l, k, mask, ex, op, *a, **kw)
        return (lambda h: h - 0.9 * (h - fn(h))) if op == "raw_zero" else fn

    broken.make_edit53 = weak
    R79._imp = lambda n, f: broken if f == "run53_probe.py" else imp_local(n, f)
    try:
        R79._run79("smoke", cfg, Vol(), Vol())
        check("a wrong zero edit stops the job", False)
    except RuntimeError as e:
        check("a wrong zero edit stops the job", "not what it should be" in str(e))
    print(f"\n{'ALL PASS' if not fails else 'FAILED: ' + '; '.join(fails)}  ({time.time() - t0:.0f}s, torch {torch.__version__})")
    sys.exit(bool(fails))


if __name__ == "__main__":
    main()
