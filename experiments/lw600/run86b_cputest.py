"""CPU test of experiments/lw600/run86b_digit_sums.py, with the tiny model, the fake lens and the helpers of run86_cputest.py.
  new      the job runs with every set and arm, no errors; the edit check passes; the arms differ; in_space starts at the question's closing bracket
  same     the four arms of Run 86 give the same answers and probabilities through the already tested script and through the new one
usage: python3 experiments/lw600/run86b_cputest.py [new|same ...]
"""
import importlib.util
import json
import shutil
import sys
import time

import run86_cputest as T  # hides modal, sets the offline flags

HERE, check = T.HERE, T.check


def load(script, code):
    code.mkdir()
    spec = importlib.util.spec_from_file_location(script, HERE / f"{script}.py")
    R = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(R)
    for f in R.CODE_FILES:
        shutil.copy(HERE / f, code / f)
    R.CODE, R.MAX_NEW, R.STORY_MAX = str(code), 2, 3
    R.PATHS = {"stories": str(HERE / "data/run21_items_v1.json"), "sums": str(HERE / "data/run16_items_v1.json"), "own": str(HERE / "data/run86_problems_v1.json"),
               "one": str(HERE / "data/run86b_sums_v1.json"), "pool": str(T.V1 / "data/taskpool.json"), "gsm": "", "results": str(T.TMP / "results")}
    return R


def setup():
    sys.path[:0] = [str(T.V1 / "src")]
    B = load("run86b_digit_sums", T.TMP / "code_b")
    jl = T.fake_jlens()
    import jsp.lm as M

    R2 = B._imp("lesion_formats")
    real = M.LM
    M.LM = lambda *a, **kw: real(*a, device="cpu", **kw)
    R2._load_lens = lambda *a: (jl.fake, "fake")
    R2.MODELS["qwen27"] = dict(R2.MODELS["qwen27"], model_id=str(T.TINY))
    return B


def test_new(B):
    res, log = T.run(B, "qwenB")
    plan = B.JOBS["qwenB"]["sets"]
    check("every set and arm, no errors", not res["errors"] and not res["skipped"] and {n: tuple(s["arms"]) for n, s in res["sets"].items()} == plan, f"{res['errors']} {res['skipped']}")
    check("edit check passes", res["edit_check"]["ok"])
    check("every row answered in every arm", all(len(a) == s["n"] for s in res["sets"].values() for a in s["arms"].values()))
    for n, s in res["sets"].items():
        t = {a: json.dumps(x, sort_keys=True) for a, x in s["arms"].items()}
        check(f"{n}: the seven arms differ", len(set(t.values())) == 7, str({a: round(x, 3) for a, x in s["sizes"].items() if x}))
        check(f"{n}: in_space has every row", len(s["in_space"]) == s["n"] and all(0 <= x["digits_spared_at_the_end"] <= 10 and x["layers"] == 31 for x in s["in_space"]), str(s["in_space"][0])[:300])
    check("no scores in the log", "right" not in log)
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(T.TINY))
    q = json.load(open(B.PATHS["one"]))["items"][:3]
    for x, o in zip(q, res["sets"]["one"]["in_space"]):
        ids = tok(x["prompt"] + " ", add_special_tokens=False).input_ids
        check(f"in_space of {x['id']} starts at the question's bracket", o["n"] == len(ids) and tok.decode(ids[o["from"]:]).lstrip().startswith(")") and tok.decode(ids[: o["from"]]).endswith(x["prompt"].split("\n")[-1].split(")")[0]), repr(tok.decode(ids[o["from"]:])))


def test_same(B):
    A = load("run86_word_problems", T.TMP / "code_a")
    four = ("intact", "mean", "zero", "random")
    A.JOBS["qwen"]["sets"], B.JOBS["qwenB"]["sets"] = {"sums": four}, {"sums": four}
    a, b = T.run(A, "qwen")[0]["sets"]["sums"], T.run(B, "qwenB")[0]["sets"]["sums"]
    check("same prompts", a["rows"] == b["rows"] and a["prompt_end"] == b["prompt_end"])
    for x in four:
        check(f"{x}: same answers and probabilities as the tested script", a["arms"][x] == b["arms"][x] and a["sizes"][x] == b["sizes"][x])


if __name__ == "__main__":
    t0 = time.time()
    parts = sys.argv[1:] or ["new", "same"]
    T.build_tiny()
    B = setup()
    for p in parts:
        {"new": test_new, "same": test_same}[p](B)
    print(f"\n{'ALL PASS' if not T.fails else 'FAILED: ' + '; '.join(T.fails)}  ({' '.join(parts)}, {time.time() - t0:.0f}s)")
    shutil.rmtree(T.TMP, ignore_errors=True)
    sys.exit(bool(T.fails))
