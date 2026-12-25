"""CPU test of experiments/lw600/run86c_partial.py, with the tiny model, the fake lens and the helpers of run86_cputest.py.
  new    both jobs run with every set and arm, no errors; the edit check passes; the arms differ; no text of the pool in the results or the log
  same   intact, mean, zero and random give the same answers and probabilities as the already tested script; mean@1.0 is mean; mean@0.0 is intact
  own    averages from the other half of the set, and one token spared, against averages taken one prompt at a time and the earlier runs' edit code
  text   the count of unchanged next tokens under the zero reset, against the library's ablation run one text at a time
usage: python3 experiments/lw600/run86c_cputest.py [new|same|own|text ...]   (parts can run side by side)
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
    real = json.load(open(HERE / "data/run21_items_v1.json"))
    keep = [x for x in real["items"] if x["story_id"] in ("st00", "st01")]
    (T.TMP / "two.json").write_text(json.dumps(dict(real, items=[keep[0], keep[3], keep[2]])))  # two stories, one in each half
    R.PATHS = {"stories": str(T.TMP / "two.json"), "sums": str(HERE / "data/run16_items_v1.json"), "own": str(HERE / "data/run86_problems_v1.json"),
               "pool": str(T.V1 / "data/taskpool.json"), "gsm": "", "results": str(T.TMP / "results")}
    return R


def setup():
    sys.path[:0] = [str(T.V1 / "src")]
    N = load("run86c_partial", T.TMP / "code_n")
    jl = T.fake_jlens()
    import jsp.lm as M

    R2 = N._imp("lesion_formats")
    real = M.LM
    M.LM = lambda *a, **kw: real(*a, device="cpu", **kw)
    R2._load_lens = lambda *a: (jl.fake, "fake")
    for k in ("qwen27", "gemma27"):
        R2.MODELS[k] = dict(R2.MODELS[k], model_id=str(T.TINY))
    return N, R2, M, jl


def test_new(N, *_):
    pool = {int(i): t["text"] for i, t in enumerate(json.load(open(N.PATHS["pool"]))["tasks"])}
    for job in N.JOBS:
        res, log = T.run(N, job)
        plan = N.JOBS[job]["sets"]
        check(f"{job}: every set and arm, no errors", not res["errors"] and not res["skipped"] and {n: tuple(s["arms"]) for n, s in res["sets"].items()} == plan, f"{res['errors']} {res['skipped']}")
        check(f"{job}: edit check passes", res["edit_check"]["ok"], str({l: round(v["size_mean_of_gap"], 3) for l, v in res["edit_check"]["layers"].items()}))
        check(f"{job}: every row answered in every arm", all(len(a) == s["n"] for s in res["sets"].values() for a in s["arms"].values()))
        for n, s in res["sets"].items():
            check(f"{job} {n}: the arms differ in size", len({round(x, 9) for x in s["sizes"].values() if x}) == len([x for x in s["sizes"].values() if x]), str({a: round(x, 4) for a, x in s["sizes"].items() if x}))
        tx = res["sets"]["text"]
        check(f"{job}: intact text is all unchanged", all(o["same"] == o["n"] > 0 for o in tx["arms"]["intact"].values()))
        check(f"{job}: no text of the pool in the results or the log", all(pool[r["pool_index"]][:25] not in json.dumps(res) + log for r in tx["rows"]) and all(set(r) == {"pool_index"} for r in tx["rows"]))
        check(f"{job}: no scores in the log", "right" not in log and "same" not in log)


def test_same(N, *_):
    A = load("run86_word_problems", T.TMP / "code_a")
    four = ("intact", "mean", "zero", "random")
    A.JOBS["gemmaA"]["sets"] = {"easy": four, "stories": four}
    N.JOBS["gemmaC"]["sets"] = {n: four + ("mean@1.0", "mean@0.0") for n in ("easy", "stories")}
    a, b = T.run(A, "gemmaA")[0]["sets"], T.run(N, "gemmaC")[0]["sets"]
    for n in ("easy", "stories"):
        for x in four:
            check(f"{n}, {x}: same answers and probabilities as the tested script", a[n]["arms"][x] == b[n]["arms"][x] and a[n]["sizes"][x] == b[n]["sizes"][x])
        check(f"{n}: a reset by the share 1 is the mean reset", b[n]["arms"]["mean@1.0"] == b[n]["arms"]["mean"])
        check(f"{n}: a reset by the share 0 is the intact model", b[n]["arms"]["mean@0.0"] == b[n]["arms"]["intact"] and b[n]["sizes"]["mean@0.0"] == 0.0)


def test_own(N, R2, M, jl):
    import torch
    from jsp.exps import common as C
    from jsp.lens import LensOps

    N.JOBS["gemmaC"]["sets"] = {"easy": ("intact", "mean_own", "mean_own_spare1"), "stories": ("mean_own",)}
    res = T.run(N, "gemmaC")[0]["sets"]
    lm = M.LM(str(T.TINY))
    ops, R9C, P21 = LensOps(lm, jl.fake, cache_layers=40), N._imp("run9c_lesion"), N._imp("run21_chain")
    band = list(range(24, 58))
    easy = [f"Math: ({a} * {b}) + {c} =" + " " for a, b, c in N.EASY[:2]]
    st = json.load(open(N.PATHS["stories"]))["items"]
    sets = {"easy": (easy, [str(a * b + c) for a, b, c in N.EASY[:2]], [0, 1]), "stories": ([lm.chat(P21.FREE_Q.format(story=x["story"], question=x["question"])) for x in st], None, [0, 1, 0])}
    for name, (prompts, gold, half) in sets.items():
        acts = [lm.run(lm.encode([p]), capture=band).acts for p in prompts]  # one prompt at a time

        def average(l, h, c):
            rows = [a[l][0].float() for a, q in zip(acts, half) if q == h]
            return {0: torch.stack([a[0] for a in rows]).mean(0), 1: torch.cat([a[1:-1] for a in rows]).mean(0), 2: torch.stack([a[-1] for a in rows]).mean(0)}[c]

        mu = {l: torch.stack([torch.stack([average(l, h, c) for c in (0, 1, 2)]) for h in (0, 1)]) for l in band}
        for arm in res[name]["arms"]:
            if arm == "intact":
                continue
            for i, p in enumerate(prompts):
                b = lm.encode([p])
                attn = b.attn.bool()
                spare = C.clean_top_tokens(lm, b, 1 if arm.endswith("spare1") else 10)
                fo = torch.tensor([1 - half[i]])
                eds = [(l, R9C._jin_edit_u(ops, R2, l, 10, attn, spare, mu[l], R2._position_classes(attn), fo)) for l in band]
                lp = lm.next_logits(b, edits=eds)[0].float()[0].log_softmax(-1)
                o = res[name]["arms"][arm][str(i)]
                same = int(lp.argmax()) == o["top"]
                if gold:
                    same = same and abs(float(lp[lm.tok(gold[i], add_special_tokens=False).input_ids[0]]) - o["lp_right"]) < 5e-3
                check(f"{name} {i}, {arm}: as the earlier code with averages from the other half", same)
    check("the two old settings differ", res["easy"]["arms"]["mean_own"] != res["easy"]["arms"]["mean_own_spare1"])


def test_text(N, R2, M, jl):
    import torch
    from jsp import interv
    from jsp.exps import common as C
    from jsp.exps import stage2 as S2
    from jsp.lens import LensOps

    N.JOBS["qwenC"]["sets"] = {"text": ("intact", "zero", "mean", "mean@0.5", "mean@0.1")}
    N.BANDS["qwen27"], N.CHECK_LAYERS["qwen27"] = (59, 59), (59,)  # one layer, so that the toy model keeps some of its next tokens
    R2.MODELS["qwen27"] = dict(R2.MODELS["qwen27"], band=[59])
    t = T.run(N, "qwenC")[0]["sets"]["text"]
    lm = M.LM(str(T.TINY))
    ops, band = LensOps(lm, jl.fake, cache_layers=40), [59]
    pool = json.load(open(N.PATHS["pool"]))["tasks"]
    for i, r in enumerate(t["rows"]):
        b = lm.encode([pool[r["pool_index"]]["text"]])
        attn = b.attn.bool()
        spare = C.clean_top_tokens(lm, b, 10)
        eds = [(l, interv.jspace_topk_ablate(ops, l, 10, attn, exclude=spare, mode="topk")) for l in band]
        a, z = S2._top1_all(lm, b)[0], S2._top1_all(lm, b, eds)[0]
        n, same = int(attn.sum()) - 1, int((a[1:] == z[1:]).sum())
        o = t["arms"]["zero"][str(i)]
        check(f"text {i}: {o['same']} of {o['n']} unchanged under the zero reset, library {same} of {n}", o["n"] == n and abs(o["same"] - same) <= 1)
    s = {a: sum(o["same"] for o in x.values()) for a, x in t["arms"].items()}
    check("some next words change and some do not", 0 < s["zero"] < s["intact"], str(s))
    check("a smaller share changes fewer next words", s["intact"] >= s["mean@0.1"] > s["mean@0.5"] > s["mean"], str(s))


if __name__ == "__main__":
    t0 = time.time()
    parts = sys.argv[1:] or ["new", "same", "own", "text"]
    T.build_tiny()
    X = setup()
    for p in parts:
        {"new": test_new, "same": test_same, "own": test_own, "text": test_text}[p](*X)
    print(f"\n{'ALL PASS' if not T.fails else 'FAILED: ' + '; '.join(T.fails)}  ({' '.join(parts)}, {time.time() - t0:.0f}s)")
    shutil.rmtree(T.TMP, ignore_errors=True)
    sys.exit(bool(T.fails))
