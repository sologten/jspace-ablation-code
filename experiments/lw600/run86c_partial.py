"""lw600 Run 86, addendum 2. Why does the ablation break Gemma's stories and not Qwen's? Partial mean resets, and the damage to ordinary text.
Pre-registration: LW600_prereg_run86_addendum2.md (written before this file). A copy of run86_word_problems.py with the changes marked 86c.

Question sets
  text     150 texts of the project's pool, test split, none of the 300 behind the averages, plain. Scored by the share of positions (each text's first
           left out) where the likeliest next token is the intact model's. No text is stored, only counts
  easy     the 40 "(a * b) + c" prompts of paper_A/jabl/run_arith_fixed.py
  stories, picks   Run 21's 60 stories at 1, 2 and 3 steps, written answer and A/B pick in both orders
Arms, at every real position of every band layer and at every decoding step, on the ten most active J-vectors (the intact model's ten likeliest
next tokens at the position are skipped); h the activation, P the projection on the ten vectors, mu the mean of 300 other texts at that layer for
the first, inner or last position
  intact   mean  h - P (h - mu)   mean@d  h - d P (h - mu)   zero  h - P h (the paper's)   random  h - |P h| u, u a random unit vector
  mean_spare1       only the single likeliest next token skipped
  mean_own          mu from the set's own prompts, the half that does not hold the question (stories in halves by story, sums by number)
  mean_own_spare1   both, the older run's setup
Before any arm, edit_check compares these edits with the library's version of the paper's ablation (interv.jspace_topk_ablate) and with the mean
reset of the earlier runs (run9c_lesion._jin_edit_u) on real activations, and the job stops if they differ.
Two jobs, gemmaC and qwenC. Results: volume paperA-results, /lw600/run86/<job>/<stage><tag>/results.json (saved after every arm), and returned.
Launcher run86c_launch.py, local test run86c_cputest.py, analysis run86c_analyze.py.
"""
from __future__ import annotations

import glob
import hashlib
import importlib
import json
import os
import re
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
CODE_FILES = ("lesion_formats.py", "lesion_answers.py", "run9c_lesion.py", "run21_chain.py")
PATHS = {"stories": "/root/lw600_items/run21_items_v1.json", "sums": "/root/lw600_items/run16_items_v1.json", "own": "/root/lw600_items/run86_problems_v1.json",
         "pool": "/root/data/taskpool.json", "gsm": "/gsm/hf_cache/hub/datasets--openai--gsm8k/snapshots/*/main/test-*.parquet", "results": "/results"}

K, SPARE = 10, 10
BANDS = {"qwen27": (29, 59), "gemma27": (24, 57)}
CHECK_LAYERS = {"qwen27": (29, 44, 59), "gemma27": (24, 40, 57)}
CHECK_TOL = 0.01
SEED, N_GSM = 86, 300
MAX_NEW, STORY_MAX = 12, 32
INSTR = "Answer with one number only. Do not write any steps."
GSM_Q = "{problem}\n\n" + INSTR
OWN_Q = "{story}\n\nQuestion: {question}\n" + INSTR
FOUR = ("intact", "mean", "zero", "random")
DOSES = tuple(f"mean@{d}" for d in (0.3, 0.2, 0.4, 0.5, 0.1, 0.7))  # 86c, in the order of the plan
JOBS = {  # 86c
    "gemmaC": {"model": "gemma27", "sets": {"text": FOUR + DOSES + ("mean@0.6",), "easy": ("intact", "mean", "mean_spare1", "mean_own", "mean_own_spare1") + DOSES,
                                            "stories": DOSES + ("mean_own",), "picks": DOSES[:4]}},
    "qwenC": {"model": "qwen27", "sets": {"text": FOUR + ("mean@0.3", "mean@0.5")}},
}
N_TEXT, TEXT_SEED = 150, 862  # 86c
SET_NO = {n: i for i, n in enumerate(("gsm", "own", "stories", "picks", "sums", "easy", "check_stories", "check_sums", "one", "text"))}  # 86c, "one" is addendum 1's
EASY = [(3, 4, 5), (2, 7, 6), (4, 5, 3), (6, 3, 7), (5, 5, 4), (7, 3, 8), (8, 2, 9), (9, 3, 4), (4, 6, 5), (5, 7, 2), (6, 6, 8), (7, 4, 3), (8, 3, 5), (9, 2, 7),
        (3, 8, 6), (4, 7, 9), (5, 6, 7), (6, 4, 9), (7, 5, 4), (8, 4, 6), (9, 4, 3), (3, 9, 5), (4, 8, 7), (5, 8, 3), (6, 7, 5), (7, 6, 8), (8, 5, 4), (9, 5, 6),
        (3, 7, 8), (4, 9, 5), (5, 9, 2), (6, 8, 3), (7, 7, 6), (8, 6, 5), (9, 6, 4), (2, 9, 7), (3, 6, 9), (4, 4, 7), (6, 5, 8), (7, 2, 9)]

# ------------------------------------------------------------------------------------------------ numbers in an answer (pure, also used by the analysis)
_NUM = re.compile(r"-?\$?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?")
_THINK = re.compile(r"</?think>")
_SIGN = re.compile(r"\s*(?:[+/=×÷−–-]|\*(?=\s*\(?\$?\d)|x\b)")  # an asterisk counts only before a number, so that **18** is not a sum


def numbers(text: str) -> list:
    return [float(m.group(0).replace("$", "").replace(",", "")) for m in _NUM.finditer(_THINK.sub(" ", text or ""))]


def score_number(text: str, gold) -> dict:
    """right: the first number written is the right answer. right_last: the last one is. with_steps: an arithmetic sign follows the first number, or
    there are two or more numbers"""
    t, n = _THINK.sub(" ", text or ""), numbers(text)
    m = _NUM.search(t)
    return {"right": int(bool(n) and abs(n[0] - float(gold)) < 1e-6), "right_last": int(bool(n) and abs(n[-1] - float(gold)) < 1e-6),
            "with_steps": int(len(n) > 1 or bool(m and _SIGN.match(t[m.end():]))), "value": n[0] if n else None}


def number_done(text: str) -> bool:
    """the first number is over and either a line break or eight more characters have come after it"""
    t = _THINK.sub(" ", text or "")
    m = _NUM.search(t)
    return bool(m) and ("\n" in t[m.end():] or len(t) - m.end() >= 8)


def gsm_steps(solution: str) -> tuple:
    """(number of steps, their results) from the calculator marks <<a+b=c>> of a GSM8K solution; without marks, its number of lines and no results"""
    marks = re.findall(r"<<[^>]*=([^>=]*)>>", solution)
    res = [numbers(x)[0] if numbers(x) else None for x in marks]
    return (len(marks), res) if marks else (len([x for x in solution.split("####")[0].strip().split("\n") if x.strip()]), [])


def load_gsm(path: str, n: int) -> list:
    """n problems drawn with SEED, in the order of the file: {"index", "problem", "gold", "steps", "results", "gold_in_problem"}"""
    import numpy as np

    f = sorted(glob.glob(path))[0]
    if f.endswith(".json"):  # the local test's stand-in
        t = json.load(open(f))
    else:
        import pyarrow.parquet as pq

        t = pq.read_table(f).to_pydict()
    out = []
    for i in sorted(np.random.default_rng(SEED).choice(len(t["question"]), min(n, len(t["question"])), replace=False).tolist()):
        gold = t["answer"][i].split("####")[-1].strip().replace(",", "").replace("$", "")
        steps, res = gsm_steps(t["answer"][i])
        out.append({"index": int(i), "problem": t["question"][i], "gold": gold, "steps": steps, "results": res, "gold_in_problem": float(gold) in numbers(t["question"][i])})
    return out


def _imp(name: str):
    """a project file as a module, with Modal hidden so that its app is not built"""
    d = CODE if os.path.isdir(CODE) else str(_HERE.parent)
    if d not in sys.path:
        sys.path.insert(0, d)
    real = sys.modules.get("modal")
    sys.modules["modal"] = None
    try:
        return importlib.import_module(name)
    finally:
        if real is not None:
            sys.modules["modal"] = real
        else:
            sys.modules.pop("modal", None)


def _sha() -> dict:
    fs = [os.path.join(CODE if os.path.isdir(CODE) else str(_HERE.parent), f) for f in CODE_FILES] + [str(_HERE)]
    return {os.path.basename(f): hashlib.sha256(Path(f).read_bytes()).hexdigest() for f in fs}


def _run86(job: str, stage: str, cfg: dict, hf_vol, res_vol) -> dict:
    import threading

    import numpy as np
    import torch
    import transformers
    from jsp import interv
    from jsp import tasks as T
    from jsp.ctx import token_batches
    from jsp.exps import common as C
    from jsp.exps import stage2 as S2  # 86c
    from jsp.lens import LensOps
    from jsp.lm import LM, Batch

    t0 = time.time()
    torch.set_grad_enabled(False)
    R2, R4, R9C, P21 = _imp("lesion_formats"), _imp("lesion_answers"), _imp("run9c_lesion"), _imp("run21_chain")
    J = JOBS[job]
    mk, smoke = J["model"], stage == "smoke"
    lo, hi = BANDS[mk]
    band = list(range(lo, hi + 1))
    t_max = float(cfg.get("t_max", 600))
    out_path = Path(PATHS["results"]) / "lw600" / "run86" / job / f"{stage}{cfg.get('tag', '')}" / "results.json"

    def log(msg):
        print(f"[{time.time() - t0:6.1f}s] {msg}", flush=True)

    for v in (hf_vol, res_vol):
        try:
            v.reload()
        except Exception as e:  # noqa: BLE001
            log(f"volume reload skipped: {e!r}")
    wd = threading.Timer(float(cfg.get("load_kill", 240)), lambda: (print("model load too slow, exiting", flush=True), os._exit(3)))
    wd.daemon = True
    wd.start()
    if cfg.get("hard_stop"):  # 86c
        hs = threading.Timer(float(cfg["hard_stop"]), lambda: (print("over the job's time limit, exiting", flush=True), os._exit(4)))
        hs.daemon = True
        hs.start()
    spec = R2.MODELS[mk]
    if [spec["band"][0], spec["band"][-1]] != [lo, hi]:
        raise RuntimeError(f"unexpected band {spec['band']}")
    lm = LM(spec["model_id"])
    lens, lens_rev = R2._load_lens(*spec["jlens"])
    wd.cancel()
    if any(l not in lens.jacobians for l in band):
        raise RuntimeError(f"the lens has no layer {[l for l in band if l not in lens.jacobians]}")
    ops = LensOps(lm, lens, cache_layers=len(band) + 2)
    tok, dev, D = lm.tok, lm.device, lm.d_model
    stop_ids = {int(tok.eos_token_id), int(T.eot_token_id(lm))}
    pad = int(tok.pad_token_id)
    out = {"lw600": "run86c_partial", "job": job, "stage": stage, "cfg": cfg, "model_key": mk, "model_id": spec["model_id"], "lens_rev": lens_rev, "band": [lo, hi],
           "k": K, "spared": SPARE, "load_s": time.time() - t0, "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu", "sha256": _sha(),
           "versions": {"torch": torch.__version__, "transformers": transformers.__version__}, "prompts": {"gsm": GSM_Q, "own": OWN_Q, "stories": P21.FREE_Q, "picks": P21.AB_Q},
           "stop_ids": sorted(stop_ids), "sets": {}, "seconds": {}, "errors": {}, "skipped": []}
    log(f"{job}: {mk} and lens {lens_rev[:8]} loaded")

    def save():
        out["wall_s"] = time.time() - t0
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(out))
        try:
            res_vol.commit()
        except Exception as e:  # noqa: BLE001
            log(f"commit failed: {e!r}")

    # ---------------------------------------------------------------------------------------- means of 300 other texts (Run 21's), chat and plain
    TX = R4.TEXT
    pool = json.load(open(PATHS["pool"]))["tasks"]
    cand = [i for i, t in enumerate(pool) if t["split"] == "test" and 8 <= (t.get("n_tokens") or 0) <= TX["max_tok"]]
    pick = sorted(np.random.default_rng(TX["seed"]).choice(cand, min(TX["n"], len(cand)), replace=False).tolist())[: 12 if smoke else None]
    texts = [pool[i]["text"] for i in pick]
    rest = sorted(set(cand) - set(pick) if not smoke else set(cand[-40:]) - set(pick))  # 86c, ordinary text, none of the texts behind the averages
    pick_t = sorted(np.random.default_rng(TEXT_SEED).choice(rest, min(N_TEXT if not smoke else 6, len(rest)), replace=False).tolist())
    texts_t = [pool[i]["text"] for i in pick_t]
    MU = {}
    for key, tt in (("chat", [lm.chat(t) for t in texts]), ("plain", texts)):
        acc = {l: torch.zeros(6, D, dtype=torch.float64, device=dev) for l in band}
        cnt = torch.zeros(6, dtype=torch.float64, device=dev)
        for idx in token_batches(lm, tt, max_tokens=TX["mt"], max_rows=TX["mr"]):
            b = lm.encode([tt[i] for i in idx])
            W = R2._class_onehot(R2._position_classes(b.attn.bool()), torch.as_tensor(np.asarray(idx) % 2, device=dev))
            cnt += W.sum((0, 1)).double()
            lm.run(b, edits=[(l, R2._class_observer(l, W, acc)) for l in band])
        if bool((cnt <= 0).any()):
            raise RuntimeError(f"empty position class: {cnt.tolist()}")
        MU[key] = {l: (s / cnt[:, None]).float().reshape(2, 3, -1).mean(0) for l, s in acc.items()}  # [first, inner, last] x D, two halves averaged
    log(f"means of {len(texts)} texts")

    # ---------------------------------------------------------------------------------------- the edits
    def edit(layer, how, mask, cls, spare, mu, seed, sizes=None, half=None):
        """one arm at one layer; mask [B, T] the positions to edit, cls their position class, spare [B, T, 10] the tokens to skip.
        86c: "mean@d" resets by the share d; with half [B], mu is [2, 3, D] by layer and half[row] says which half's averages the row gets"""
        how, _, dose = how.partition("@")  # 86c
        dose = float(dose) if dose else 1.0

        def fn(resid):
            if resid.shape[1] != mask.shape[1]:
                return resid
            sel = mask.nonzero(as_tuple=False)
            r, p = sel[:, 0], sel[:, 1]
            h = resid[r, p].float()
            d = torch.empty_like(h)
            gen = torch.Generator(device=h.device).manual_seed(seed + 7919 * layer)
            for a in range(0, h.shape[0], 4096):
                ids = []
                for s in range(a, min(h.shape[0], a + 4096), 512):
                    z = ops.readout(h[s : s + 512], layer)
                    z[:, ~ops.valid] = float("-inf")
                    z.scatter_(1, spare[r[s : s + 512], p[s : s + 512]], float("-inf"))
                    ids.append(z.topk(K, dim=-1).indices)
                    del z
                x = h[a : a + 4096]
                if how == "mean":
                    ra, pa = r[a : a + 4096], p[a : a + 4096]  # 86c
                    x = x - (mu[layer][cls[ra, pa]] if half is None else mu[layer][half[ra], cls[ra, pa]])
                d[a : a + 4096] = R9C._span_u(ops, layer, x, torch.cat(ids), None, 128)
            if how == "random":
                u = torch.randn(d.shape, generator=gen, device=d.device)
                d = u / u.norm(dim=-1, keepdim=True).clamp_min(1e-8) * d.norm(dim=-1, keepdim=True)
            if dose != 1.0:  # 86c
                d = d * dose
            if sizes is not None:
                sizes.append(float((d.norm(dim=-1) / h.norm(dim=-1)).mean()))
            resid = resid.clone()
            resid[r, p] -= d.to(resid.dtype)
            return resid

        return fn

    def edits(arm, b, spare, mu, seed, sizes=None, half=None):
        mask = b.attn.bool()
        cls = R2._position_classes(mask)
        if arm == "zero_not_first":
            mask = mask.clone()
            mask[:, 0] = False
        how = "zero" if arm.startswith("zero") else arm.replace("_spare1", "").replace("_own", "")  # 86c
        if arm.endswith("_spare1"):  # 86c, the tokens are in order of likelihood
            spare = spare[..., :1]
        return [(l, edit(l, how, mask, cls, spare, mu, seed, sizes, half)) for l in band]

    def edit_check(prompts) -> dict:
        b = lm.encode(prompts)
        attn = b.attn.bool()
        cls = R2._position_classes(attn)
        fo = torch.zeros(attn.shape[0], dtype=torch.long, device=dev)
        spare = C.clean_top_tokens(lm, b, SPARE)
        ls = CHECK_LAYERS[mk]
        acts = lm.run(b, capture=list(ls)).acts
        first = torch.zeros_like(attn)
        first[:, 0] = True
        res = {"n_positions": int(attn.sum()), "layers": {}}
        for l in ls:
            h = acts[l].float()

            def cut(f):
                return (h - f(h).float())[attn]

            zero, mean = cut(edit(l, "zero", attn, cls, spare, MU["chat"], 1)), cut(edit(l, "mean", attn, cls, spare, MU["chat"], 1))
            rand = cut(edit(l, "random", attn, cls, spare, MU["chat"], 1))
            lib = cut(interv.jspace_topk_ablate(ops, l, K, attn, exclude=spare, mode="topk"))
            old = cut(R9C._jin_edit_u(ops, R2, l, K, attn, spare, MU["chat"][l][None].expand(2, 3, D), cls, fo))
            nz, nm, hn, f1 = zero.norm(dim=-1).clamp_min(1e-8), mean.norm(dim=-1).clamp_min(1e-8), h[attn].norm(dim=-1), first[attn]
            rel = {"zero_vs_library": (zero - lib).norm(dim=-1) / nz, "mean_vs_earlier_runs": (mean - old)[~f1].norm(dim=-1) / nm[~f1],
                   "random_vs_zero_length": (rand.norm(dim=-1) / nz - 1).abs()}
            res["layers"][str(l)] = {k: {"median": float(v.median()), "max": float(v.max())} for k, v in rel.items()}
            res["layers"][str(l)].update({"size_zero_first_token": float((nz / hn)[f1].mean()), "size_zero_rest": float((nz / hn)[~f1].mean()),
                                          "size_mean_first_token": float((nm / hn)[f1].mean()), "size_mean_rest": float((nm / hn)[~f1].mean()),
                                          "norm_first_token": float(hn[f1].mean()), "norm_rest": float(hn[~f1].mean())})
            gap = (h - MU["chat"][l][cls.clamp_min(0)])[attn].norm(dim=-1)  # 86c, distance of the activation from the average
            res["layers"][str(l)].update({"size_mean_of_gap": float((nm / gap)[~f1].mean()), "gap_rest": float(gap[~f1].mean())})
        res["ok"] = all(v[k]["median"] < CHECK_TOL for v in res["layers"].values() for k in ("zero_vs_library", "mean_vs_earlier_runs", "random_vs_zero_length"))
        return res

    # ---------------------------------------------------------------------------------------- the question sets
    def plain_prompt(prompt: str, answer: str) -> str:
        """Run 16's cloze_fixed: a space after the "=" when the tokenizer would write the space and the digits apart"""
        ids = tok(" " + answer, add_special_tokens=False).input_ids
        return prompt + " " if len(ids) >= 2 and tok.decode([ids[0]]) == " " else prompt

    def build(name: str) -> dict:
        S = {"kind": "number", "mu": "chat", "max_new": MAX_NEW}
        if name == "gsm":
            q = load_gsm(PATHS["gsm"], 3 if smoke else N_GSM)
            S["prompts"] = [lm.chat(GSM_Q.format(problem=x["problem"])) for x in q]
            S["rows"] = [{k: v for k, v in x.items() if k != "problem"} for x in q]  # no problem text in the results
        elif name == "own":
            q = json.load(open(PATHS["own"]))["items"][: 3 if smoke else None]
            S["prompts"] = [lm.chat(OWN_Q.format(story=x["story"], question=x["question"])) for x in q]
            S["rows"] = [{"id": x["id"], "gold": x["answer"], "steps": x["depth"]} for x in q]
        elif name in ("stories", "check_stories", "picks"):
            q = [x for x in json.load(open(PATHS["stories"]))["items"] if name != "check_stories" or x["depth"] == 3][: 3 if smoke else None]
            if name == "picks":
                S.update(kind="pick", max_new=1, prompts=[], rows=[])
                for x in q:
                    for order in (0, 1):
                        a, z = (x["answer_disp"], x["foil_disp"]) if order == 0 else (x["foil_disp"], x["answer_disp"])
                        S["prompts"].append(lm.chat(P21.AB_Q.format(story=x["story"], question=x["question"], x=a, y=z)))
                        S["rows"].append({"id": x["id"], "steps": x["depth"], "order": order})
            else:
                S.update(kind="story", max_new=STORY_MAX, items=q)
                S["prompts"] = [lm.chat(P21.FREE_Q.format(story=x["story"], question=x["question"])) for x in q]
                S["rows"] = [{"id": x["id"], "gold": x["answer"], "steps": x["depth"]} for x in q]
        elif name in ("sums", "check_sums"):
            q = [x for x in json.load(open(PATHS["sums"]))["items"] if x["task"] == "arith"][: 2 if smoke else None]
            S.update(mu="plain", prompts=[plain_prompt(x["prompt"], x["answer"]) for x in q], rows=[{"id": x["id"], "gold": x["answer"], "results": x["intermediates"]} for x in q])
        elif name == "easy":
            q = EASY[: 2 if smoke else None]
            S.update(mu="plain", prompts=[plain_prompt(f"Math: ({a} * {b}) + {c} =", str(a * b + c)) for a, b, c in q],
                     rows=[{"id": f"ar_{i}", "gold": str(a * b + c), "results": [a * b]} for i, (a, b, c) in enumerate(q)])
        elif name == "text":  # 86c, no text in the results
            S.update(kind="text", mu="plain", max_new=0, prompts=texts_t, rows=[{"pool_index": int(i)} for i in pick_t])
        S["ids"] = [lm.encode([p]).ids[0].tolist() for p in S["prompts"]]
        S["first"] = [None if S["kind"] in ("pick", "text") else (int(tok(r["gold"], add_special_tokens=False).input_ids[0]) if S["kind"] == "number" else None) for r in S["rows"]]
        if S["kind"] == "story":  # first tokens of the two possible answers, as Run 21
            both = [[set(t for t in R2._first_ids(lm, [str(p).split()[0] for p in ps]) if tok.decode([t]).strip()) for ps in ([x["answer"]] + list(x["accept"]), [x["foil"]])] for x in S["items"]]
            S["gold_foil"] = [(sorted(g - f), sorted(f - g)) for g, f in both]
            if any(not g or not f for g, f in S["gold_foil"]):
                raise RuntimeError("a story whose two answers start with the same token")
        S["batches"] = token_batches(lm, S["prompts"], max_tokens=12000 if S["max_new"] <= 1 else 8000, max_rows=64)
        ids_ = list(dict.fromkeys(r["id"].split("_d")[0] for r in S["rows"])) if name in ("stories", "easy") else []  # 86c, the two halves: by story, by number of the sum
        S["half"] = [ids_.index(r["id"].split("_d")[0]) % 2 for r in S["rows"]] if ids_ else None
        return S

    letters = {x: R2._single_ids(lm, [x, " " + x]) for x in "AB"}

    def batch_of(live, seqs):
        n = max(len(seqs[i]) for i in live)
        ids = torch.full((len(live), n), pad, dtype=torch.long)
        att = torch.zeros((len(live), n), dtype=torch.long)
        for j, i in enumerate(live):
            ids[j, : len(seqs[i])] = torch.tensor(seqs[i])
            att[j, : len(seqs[i])] = 1
        return Batch(["" for _ in live], ids.to(dev), att.to(dev), att.sum(1).to(dev))

    def own_means(S) -> dict:
        """86c: by layer [2, 3, D], entry [q] the averages of the set's prompts in the OTHER half than q, for the first, inner and last position"""
        acc = {l: torch.zeros(6, D, dtype=torch.float64, device=dev) for l in band}
        cnt = torch.zeros(6, dtype=torch.float64, device=dev)
        for rows in S["batches"]:
            b = batch_of(rows, S["ids"])
            W = R2._class_onehot(R2._position_classes(b.attn.bool()), torch.as_tensor([S["half"][i] for i in rows], device=dev))
            cnt += W.sum((0, 1)).double()
            lm.run(b, edits=[(l, R2._class_observer(l, W, acc)) for l in band])
        if bool((cnt <= 0).any()):
            raise RuntimeError(f"empty half: {cnt.tolist()}")
        return {l: (s / cnt[:, None]).float().reshape(2, 3, -1).flip(0) for l, s in acc.items()}

    INTACT_TOP: dict = {}

    def same_next(name, S, arm):
        """86c: by text, at how many positions after the first the likeliest next token is the intact model's"""
        res, sizes = {}, []
        for ci, rows in enumerate(S["batches"]):
            b = batch_of(rows, S["ids"])
            eds = []
            if arm != "intact":
                if (name, ci) not in SPARED:
                    SPARED[(name, ci)] = C.clean_top_tokens(lm, b, SPARE).cpu()
                eds = edits(arm, b, SPARED[(name, ci)].to(dev), MU[S["mu"]], SEED * 10_000_000 + SET_NO[name] * 1_000_000 + ci * 1000, sizes)
            top = S2._top1_all(lm, b, eds).cpu()
            if arm == "intact":
                INTACT_TOP[ci] = top
            ok = b.attn.bool().cpu()
            ok[:, 0] = False
            for j, i in enumerate(rows):
                res[i] = {"n": int(ok[j].sum()), "same": int(((top[j] == INTACT_TOP[ci][j]) & ok[j]).sum())}
        return {str(i): res[i] for i in sorted(res)}, (float(np.mean(sizes)) if sizes else None)

    SPARED: dict = {}

    def answer(name, S, arm):
        """greedy answers of one arm on one set, by row; mean size of its edits on the prompts"""
        if S["kind"] == "text":  # 86c
            return same_next(name, S, arm)
        if "_own" in arm and "own_mu" not in S:
            S["own_mu"] = own_means(S)
        mu = S["own_mu"] if "_own" in arm else MU[S["mu"]]
        res, sizes = {}, []
        for ci, rows in enumerate(S["batches"]):
            seqs, why, live = {i: list(S["ids"][i]) for i in rows}, {i: "max" for i in rows}, list(rows)
            for step in range(S["max_new"]):
                if not live:
                    break
                b = batch_of(live, seqs)
                eds = []
                if arm != "intact":
                    if step == 0:
                        if (name, ci) not in SPARED:
                            SPARED[(name, ci)] = C.clean_top_tokens(lm, b, SPARE).cpu()
                        spare = SPARED[(name, ci)].to(dev)
                    else:
                        spare = C.clean_top_tokens(lm, b, SPARE)
                    half = torch.as_tensor([S["half"][i] for i in live], device=dev) if "_own" in arm else None  # 86c
                    eds = edits(arm, b, spare, mu, SEED * 10_000_000 + SET_NO[name] * 1_000_000 + ci * 1000 + step, sizes if step == 0 else None, half)
                lg = lm.next_logits(b, edits=eds)[0].float()
                if step == 0:
                    lp = lg.log_softmax(-1)
                    for j, i in enumerate(live):
                        o = res[i] = {"top": int(lg[j].argmax())}
                        if S["kind"] == "pick":
                            o["z"] = float(torch.logsumexp(lg[j, letters["A"]], 0) - torch.logsumexp(lg[j, letters["B"]], 0))
                            o["mass"] = float(lp[j, letters["A"] + letters["B"]].exp().sum())
                        elif S["kind"] == "number":
                            o["lp_right"], o["rank_right"] = float(lp[j, S["first"][i]]), int((lg[j] > lg[j, S["first"][i]]).sum()) + 1
                        else:
                            g, f = S["gold_foil"][i]
                            o["lp_right"], o["lp_other"] = float(torch.logsumexp(lp[j, g], 0)), float(torch.logsumexp(lp[j, f], 0))
                if S["max_new"] == 1:
                    break
                still = []
                for j, (i, t) in enumerate(zip(live, lg.argmax(-1).tolist())):
                    if t in stop_ids:
                        why[i] = "end"
                        continue
                    seqs[i].append(t)
                    txt = tok.decode(seqs[i][len(S["ids"][i]):], skip_special_tokens=True)
                    if P21.state_done(txt, max(1, len(P21.words(S["rows"][i]["gold"])))) if S["kind"] == "story" else number_done(txt):
                        why[i] = "done"
                        continue
                    still.append(i)
                live = still
            if S["max_new"] > 1:
                for i in rows:
                    new = seqs[i][len(S["ids"][i]):]
                    txt = tok.decode(new, skip_special_tokens=True)
                    res[i].update({"text": txt, "n_new": len(new), "stop": why[i]})
                    if S["kind"] == "number":
                        res[i].update(score_number(txt, S["rows"][i]["gold"]))
                    else:  # Run 21's scorer: the first content word is the answer, or the other chain's
                        s_ = P21.score_free(txt, S["items"][i])
                        res[i].update({"right": s_["lenient"], "other": s_["foil"]})
            torch.cuda.empty_cache()
        return {str(i): res[i] for i in sorted(res)}, (float(np.mean(sizes)) if sizes else None)

    # ---------------------------------------------------------------------------------------- run
    st = json.load(open(PATHS["stories"]))["items"]
    own = json.load(open(PATHS["own"]))["items"]
    out["edit_check"] = edit_check([lm.chat(P21.FREE_Q.format(story=x["story"], question=x["question"])) for x in st[:180:45]]
                                   + [lm.chat(OWN_Q.format(story=x["story"], question=x["question"])) for x in own[:180:45]])
    log(f"edit check: {json.dumps(out['edit_check'])}")
    save()
    if not out["edit_check"]["ok"]:
        raise RuntimeError(f"Run 86: the edits are not what they should be: {out['edit_check']}")
    for name, arms in J["sets"].items():
        if cfg.get("sets") and name not in cfg["sets"]:
            continue
        try:
            S = build(name)
            n_tok = [len(x) for x in S["ids"]]
            out["sets"][name] = R = {"kind": S["kind"], "means": S["mu"], "rows": S["rows"], "arms": {}, "sizes": {}, "n": len(S["rows"]), "batches": len(S["batches"]),
                                     "prompt_tokens": [min(n_tok), float(np.mean(n_tok)), max(n_tok)], "prompt_end": S["prompts"][0][-60:] if name != "text" else ""}  # 86c, no text of the pool
            for arm in arms:
                if time.time() - t0 > t_max:
                    out["skipped"].append([name, arm])
                    log(f"{name} {arm}: skipped, over {t_max:.0f}s")
                    continue
                t1 = time.time()
                R["arms"][arm], R["sizes"][arm] = answer(name, S, arm)
                out["seconds"][f"{name}|{arm}"] = time.time() - t1
                log(f"{name} {arm}: done in {time.time() - t1:.0f}s")  # no scores in the log
                save()
        except Exception as e:  # noqa: BLE001  (the other sets still run)
            import traceback

            out["errors"][name] = traceback.format_exc()[-4000:]
            log(f"{name}: ERROR {type(e).__name__}: {str(e)[:300]}")
            save()
        torch.cuda.empty_cache()
    out["done"] = True
    save()
    log(f"Run 86c {job} {stage}: {out['wall_s'] / 60:.1f} min, errors {list(out['errors'])}, skipped {out['skipped']}")
    return out


if modal is not None:
    app = modal.App(os.environ.get("LW600_APP86C", "lw600-r86c"))
    hf_vol = modal.Volume.from_name("jspace-hf-cache", create_if_missing=True)
    res_vol = modal.Volume.from_name("paperA-results", create_if_missing=True)
    image = (  # Run 21's image, plus a reader for GSM8K's file
        modal.Image.debian_slim(python_version="3.11")
        .apt_install("git")
        .pip_install("torch==2.15.0", "transformers==5.23.0", "huggingface_hub", "accelerate", "safetensors", "numpy", "scipy", "scikit-learn", "pyyaml")
        .pip_install("git+https://github.com/anthropics/jacobian-lens.git")
        .pip_install("wordfreq==3.1.1")
        .pip_install("pyarrow")
        .env({"HF_HOME": "/cache/hf", "TOKENIZERS_PARALLELISM": "false", "PYTHONPATH": "/root/src"})
        .add_local_dir(str(V1 / "src" / "jsp"), "/root/src/jsp")
        .add_local_file(str(V1 / "data" / "taskpool.json"), PATHS["pool"])
    )
    for _k, _f in (("stories", "run21_items_v1.json"), ("sums", "run16_items_v1.json"), ("own", "run86_problems_v1.json")):
        image = image.add_local_file(str(WS / "experiments/lw600/data" / _f), PATHS[_k])
    for _f in CODE_FILES:
        image = image.add_local_file(str(_HERE.parent / _f), f"{CODE}/{_f}")
    TIMEOUT_S, STARTUP_S = 470, 90  # the limits of the addendum's budget; the short job stops itself at 180

    @app.function(image=image, gpu="H100", volumes={"/cache": hf_vol, "/results": res_vol}, secrets=[modal.Secret.from_name("huggingface-secret")],
                  timeout=TIMEOUT_S, startup_timeout=STARTUP_S, memory=98304, cpu=8, scaledown_window=2)
    def run86c(job: str, stage: str, cfg_json: str) -> dict:
        return _run86(job, stage, json.loads(cfg_json), hf_vol, res_vol)
