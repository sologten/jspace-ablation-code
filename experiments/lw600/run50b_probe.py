"""lw600 Run 50b: Run 50 with forced-choice answers (pre-registration LW600_prereg_run50b.md, binding; Run 50's LW600_prereg_run50.md stays
the reference for the question, arms and labels). Modal app lw600-r50b (env LW600_APP50B); functions run50b_smoke and run50b.

Built on run50_probe.py (imported with Modal hidden, not modified): the suite loader (packages without __init__, openai stub, the suite's
ModelWrapper subclassed with only its client replaced), the client (LocalChatClient), the GPU engine (Run 44's loop: every step the whole
sequence, run44's batch_of, C.clean_top_tokens recomputed, run44's make_edits at every real position, greedy, no cache), the per-game
measures and the anchor / rendering / means / closures code. What Run 50b adds:

Forced choice (ForcedEngine). The chat is rendered as before (lm.chat, thinking off) with the opening of the reply appended through the
harness's own prefill argument (lm.chat(..., prefill=OPEN)), so the opening tag's tokens are real positions that the edits reach.
  wcst, rapm_mc   OPEN "<answer>"; ONE step; the greedy token is the answer; the reply is "<answer>" + decode(token).strip() + "</answer>".
                  At that step the logits of the option digits are stored: for each option d (1-4 WCST, 1-8 RAPM) the single-token ids
                  of "d" and " d" (lesion_formats._single_ids, the harness's rule); the option's logit is the largest of its forms; the
                  choice is the option with the largest logit (choice accuracy = share of turns where it is the right option)
  rapm_gen        OPEN "<answer>"; greedy until the new text contains "</answer>", an end-of-turn id, or 16 new tokens; the reply is
                  "<answer>" + text before "</answer>" + "</answer>"
  swm             OPEN from cfg["swm_open"] (see the run report: the pre-registration's "<answer>(" assumes coordinates, but the suite's
                  text SWM asks for a box number); "box": OPEN "<answer>", one step, like the WCST; "paren": OPEN "<answer>(", greedy
                  until ")" or 8 new tokens, reply "<answer>(" + text up to ")" (closed if missing) + "</answer>"
SWM's plain question: SWM.main.swm_main is called with main.py's swm defaults (vllm, 6 boxes, 1 token type, runs 1, max_tokens 512 ->
the wrapper does not use it in forced mode, think_budget 64, notes False, image False, image_only False, prompt_cache True, stateless
False) except cot=None, so text_swm's `if cot is not None` sends "Answer only with your final answer. Which of the 6 boxes ...".
RAPM batching: before the suite runs an arm's RAPM pass, the 30 conversations it will send (its build_text_system_prompt and
format_text_item_prompt with main.py's rapm defaults) are rendered and generated together in one padded batch (run44's batch_of, rows
drop out when done); the suite's own calls are then answered from that cache by exact token sequence (a miss is generated alone and
counted). Free mode (the equality check): Run 50's loop, up to 16 new tokens, no opening tag.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time
import traceback
from pathlib import Path

try:
    import modal
except ImportError:
    modal = None

_HERE = Path(__file__).resolve()
WS = _HERE.parents[2] if len(_HERE.parents) >= 3 else _HERE.parent
CODE = "/root/lw600_code"


def _p50():
    if "run50_probe_r50b" in sys.modules:
        return sys.modules["run50_probe_r50b"]
    p = f"{CODE}/run50_probe.py" if os.path.exists(f"{CODE}/run50_probe.py") else str(_HERE.parent / "run50_probe.py")
    real = sys.modules.get("modal")
    sys.modules["modal"] = None
    try:
        spec = importlib.util.spec_from_file_location("run50_probe_r50b", p)
        mod = importlib.util.module_from_spec(spec)
        sys.modules["run50_probe_r50b"] = mod
        spec.loader.exec_module(mod)
    finally:
        if real is not None:
            sys.modules["modal"] = real
        else:
            sys.modules.pop("modal", None)
    return mod


P50 = _p50()
SEED_BASE = P50.SEED_BASE
GEN_ARMS = ("INTACT", "CONTROL", "HEAVY", "LATE")
GAMES = dict(P50.GAMES)
N_OPT = {"wcst": 4, "rapm_mc": 8, "swm": 6}
RAPM_GEN_MAX = 16
SWM_PAREN_MAX = 8
FREE_MAX = 16


# ======================================================================================== how the suite is called
def call_suite(S: dict, test: str, eval_data=None, smoke: bool = False, wcst_trials=None):
    """one game through the suite: main.py's orchestrate (WCST, RAPM) or SWM.main.swm_main with main.py's defaults and cot=None"""
    if test == "wcst":
        sys.argv = ["main.py", "wcst", "--max_tokens", str(FREE_MAX)] + (["--max_trials", str(wcst_trials)] if wcst_trials else [])
        return S["main"].orchestrate()
    if test == "swm":
        return S["swm_main"].swm_main(model=None, model_source="vllm", n_boxes=6, n_tokens=1, cot=None, runs=1, max_tokens=512, think_budget=64,
                                      notes=False, image=False, api_key=None, image_only=False, prompt_cache=True, stateless=False)
    mode = test.split("_")[1]
    sys.argv = ["main.py", "rapm", "--mode", "text", "--eval_data", str(eval_data), "--answer_mode", mode, "--max_tokens", str(RAPM_GEN_MAX if mode == "gen" else 16)]
    return S["main"].orchestrate()


def rapm_args(mode: str, eval_data: str):
    """main.py's rapm defaults (the fields build_text_system_prompt reads)"""
    return argparse.Namespace(model="Qwen/Qwen3-32B", model_source="vllm", mode="text", eval_data=eval_data, cot=False, patterns=False, max_tokens=16,
                              think_budget=256, answer_mode=mode)


def rapm_conversations(S: dict, mode: str, eval_data: str) -> list:
    """the messages the suite's run_text_rapm_evaluation will send, item by item (init_chat(system); send_message(prompt))"""
    R = S["rapm"]
    args = rapm_args(mode, eval_data)
    sp = R.build_text_system_prompt(args)
    items = R.load_text_rapm_jsonl(eval_data)
    return [[{"role": "system", "content": sp}, {"role": "user", "content": R.format_text_item_prompt(it, mode)}] for it in items]


def run_game(S: dict, ref: dict, engine, test: str, s: int, scratch: str, *, eval_data=None, smoke=False, deadline=None, wcst_trials=None) -> dict:
    """run50_probe.run_game with call_suite in place of the bare orchestrate()"""
    import contextlib
    import io
    import random

    import numpy as np

    root = Path(scratch)
    root.mkdir(parents=True, exist_ok=False)
    (root / "data").mkdir()
    ref["engine"] = engine
    engine.new_game(deadline, P50.STREAM[test])
    engine.test = test
    old_argv, old_cwd = sys.argv, os.getcwd()
    buf = io.StringIO()
    err = None
    t0 = time.time()
    seed = SEED_BASE + int(s)
    try:
        os.chdir(root)
        if test.startswith("rapm") and hasattr(engine, "prefetch"):
            engine.prefetch(rapm_conversations(S, test.split("_")[1], eval_data))
        random.seed(seed)
        np.random.seed(seed)
        with contextlib.redirect_stdout(buf):
            call_suite(S, test, eval_data, smoke, wcst_trials)
    except BaseException as e:  # noqa: BLE001
        if isinstance(e, KeyboardInterrupt):
            raise
        err = {"error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()[-3000:]}
    finally:
        sys.argv = old_argv
        os.chdir(old_cwd)
    out = buf.getvalue()
    rec = {"test": test, "arm": engine.arm, "s": int(s), "seed": seed, "mode": "free" if getattr(engine, "free", False) else "forced",
           "seconds": round(time.time() - t0, 2), "turns": engine.turns, "engine_errors": engine.errors, "timeguard": engine.timeguard,
           "stopped_at_turns": getattr(engine, "stopped_at_turns", False), "exception": err, "stdout_tail": out[-4000:], "files": P50._collect(root),
           "cache_misses": getattr(engine, "misses", 0), "cache_left": len(getattr(engine, "cache", {}) or {})}
    status, reason = "done", None
    if engine.timeguard:
        status, reason = "missing", ("smoke turn cap reached" if rec["stopped_at_turns"] else "time guard (t_kill): the game was stopped")
    elif engine.errors:
        status, reason = "crashed", "client error: " + engine.errors[0]["error"]
    elif "failed with error" in out:
        status, reason = "crashed", "the suite reported: " + out[out.find("failed with error") - 20:][:300]
    elif not engine.turns:
        status, reason = "crashed", "no model call"
    try:
        rec["metrics"] = game_metrics(S, test, rec)
    except Exception as e:  # noqa: BLE001
        rec["metrics"] = None
        if status == "done":
            status, reason = "crashed", f"metrics: {type(e).__name__}: {e}"
    if err is not None and status == "done":
        if test == "swm" and rec["metrics"] is not None and "ZeroDivisionError" in err["error"]:
            reason = "swm_main's closing summary raised ZeroDivisionError after saving (every guess invalid); files complete"
        else:
            status, reason = "crashed", "exception: " + err["error"]
    rec["status"], rec["reason"] = status, reason
    return rec


def game_metrics(S: dict, test: str, rec: dict) -> dict:
    m = P50.game_metrics(S, test, rec)
    turns = rec["turns"]
    if test in ("wcst", "rapm_mc") and turns and all("choice" in t for t in turns):
        if test == "wcst":
            k = [k for k in rec["files"] if k.startswith("WCST/data/text/") and k.endswith(".json") and not any(x in k for x in ("_history", "_reasoning", "_usage"))][0]
            truth = [int(r["true_ans"]) for r in rec["files"][k]["run_1"]]
        else:
            k = [k for k in rec["files"] if k.startswith("rapm_data/") and k.endswith("_results.json")][0]
            truth = [int(r["correct_index"]) + 1 for r in rec["files"][k]]
        if len(truth) != len(turns):
            raise RuntimeError(f"choice: {len(truth)} answers vs {len(turns)} turns")
        hit = [int(t["choice"] == y) for t, y in zip(turns, truth)]
        m["choice_n"] = len(hit)
        m["choice_correct"] = sum(hit)
        m["choice_accuracy"] = sum(hit) / len(hit)
        m["choice_per_turn"] = hit
        m["greedy_is_digit"] = sum(1 for t in turns if t.get("greedy_is_option"))
    return m


# ======================================================================================== the forced-choice engine
def form_reply(kind: str, raw: str) -> str:
    """the reply handed to the suite and stored in its history"""
    if kind == "one":
        return "<answer>" + raw.strip() + "</answer>"
    if kind == "gen":
        return "<answer>" + raw.split("</answer>")[0] + "</answer>"
    body = raw.split(")")[0] + ")" if ")" in raw else raw + ")"
    return "<answer>(" + body + "</answer>"


def make_forced_engine_class(P50mod):
    class ForcedEngine(P50mod.GpuEngine):
        def __init__(self, arm, a, G, swm_open=None):
            super().__init__(arm, a, G)
            self.test, self.free, self.swm_open = None, False, swm_open
            self.cache, self.misses, self.max_turns, self.stopped_at_turns = {}, 0, None, False

        def new_game(self, deadline=None, stream=0):
            super().new_game(deadline, stream)
            self.cache, self.misses, self.stopped_at_turns = {}, 0, False

        def check_deadline(self):
            if self.max_turns is not None and len(self.turns) >= self.max_turns:
                self.timeguard = True
                self.stopped_at_turns = True
                raise P50mod.TimeGuard("smoke turn cap")
            super().check_deadline()

        def opening(self):
            if self.test == "swm":
                if self.swm_open not in ("box", "paren"):
                    raise RuntimeError("Run 50b: SWM opening not decided (cfg swm_open)")
                return "<answer>(" if self.swm_open == "paren" else "<answer>"
            return "<answer>"

        def render_open(self, messages, opening: str) -> list:
            lm = self.G["lm"]
            sys_ = messages[0]["content"] if messages and messages[0]["role"] == "system" else None
            rest = list(messages[1:] if sys_ is not None else messages)
            hist = [{"role": m["role"], "content": m["content"]} for m in rest[:-1]]
            s = lm.chat(rest[-1]["content"], system=sys_, history=hist or None, prefill=opening)
            return lm.encode([s]).ids[0].tolist()

        def kind(self):
            if self.test in ("wcst", "rapm_mc") or (self.test == "swm" and self.swm_open == "box"):
                return "one"
            if self.test == "rapm_gen":
                return "gen"
            return "paren"

        def batch(self, seqs: list, kind: str) -> list:
            """Run 44's loop on a padded batch of opened sequences; returns one result dict per row"""
            G = self.G
            torch, lm, tok = G["torch"], G["lm"], G["tok"]
            seqs = [list(x) for x in seqs]
            start = [len(x) for x in seqs]
            res = [None] * len(seqs)
            live = list(range(len(seqs)))
            max_new = 1 if kind == "one" else (RAPM_GEN_MAX if kind == "gen" else SWM_PAREN_MAX)
            nopt = N_OPT.get(self.test, 8)
            for step in range(max_new):
                if not live:
                    break
                self.check_deadline()
                b = G["batch_of"](live, {i: seqs[i] for i in live})
                if self.a["mode"] == "clean":
                    eds = []
                else:
                    ex = G["C"].clean_top_tokens(lm, b, G["R2"].EK) if self.a["mode"] in G["EX_MODES"] else None
                    eds = G["make_edits"](self.a, {"fold": [0] * len(seqs)}, b, live, self.stream, self.turn_i * 1000 + step, None, ex)
                lg, _ = lm.next_logits(b, edits=eds)
                lg = lg.float()
                nxt = lg.argmax(-1).tolist()
                still = []
                for j, i in enumerate(live):
                    t = int(nxt[j])
                    if step == 0:
                        dl = {str(d): max(float(lg[j, x]) for x in G["digit_ids"][d]) for d in range(1, nopt + 1) if G["digit_ids"][d]}
                        res[i] = {"digits": dl, "choice": int(max(dl, key=dl.get)) if dl else None, "greedy_id": t}
                    if kind == "one":
                        res[i]["stop"] = "forced"
                        res[i]["gen"] = [t]
                        continue
                    if t in G["eos"]:
                        res[i]["stop"] = "eos"
                        continue
                    seqs[i].append(t)
                    txt = tok.decode(seqs[i][start[i]:], skip_special_tokens=True)
                    if (kind == "gen" and "</answer>" in txt) or (kind == "paren" and ")" in txt):
                        res[i]["stop"] = "close"
                        continue
                    still.append(i)
                for i in still:
                    if step == max_new - 1:
                        res[i]["stop"] = "max"
                live = still if step < max_new - 1 else []
                del b, lg
            torch.cuda.empty_cache()
            for i, r in enumerate(res):
                g = r["gen"] if kind == "one" else seqs[i][start[i]:]
                raw = tok.decode(g, skip_special_tokens=True)
                r.update({"raw": raw, "reply": form_reply(kind, raw), "n_prompt": start[i], "n_new": len(g),
                          "greedy_is_option": kind == "one" and raw.strip() in [str(d) for d in range(1, nopt + 1)]})
            return res

        def prefetch(self, conversations: list):
            """generate the RAPM pass in one batch; the suite's calls are answered from the cache"""
            if self.free:
                return
            op = self.opening()
            seqs = [self.render_open(m, op) for m in conversations]
            out = self.batch(seqs, self.kind())
            self.cache = {}
            for sq, r in zip(seqs, out):
                self.cache.setdefault(tuple(sq), []).append(r)

        def _gen(self, messages, max_tokens: int):
            if self.free:
                return super()._gen(messages, max_tokens)
            sq = self.render_open(messages, self.opening())
            hit = self.cache.get(tuple(sq))
            if hit:
                r = hit.pop(0)
                if not hit:
                    self.cache.pop(tuple(sq))
            else:
                if self.test and self.test.startswith("rapm"):
                    self.misses += 1
                r = self.batch([sq], self.kind())[0]
            extra = {k: r[k] for k in ("digits", "choice", "raw", "greedy_is_option") if k in r}
            return r["reply"], r["stop"], r["n_prompt"], r["n_new"], extra

    return ForcedEngine


# ======================================================================================== container
def _run50b(stage: str, cfg: dict, hf_vol, res_vol) -> dict:
    import numpy as np
    import torch
    import transformers
    from jsp import tasks as T
    from jsp.ctx import token_batches
    from jsp.exps import common as C
    from jsp.exps import stage2 as S2
    from jsp.lens import LensOps
    from jsp.lm import LM, Batch

    torch.set_grad_enabled(False)
    t_start = time.time()
    smoke = stage == "smoke"
    tag = str(cfg.get("tag", ""))
    t_hard, t_kill = float(cfg["t_hard"]), float(cfg["t_kill"])
    arms = list(cfg["arms"])
    out_path = Path("/results/lw600/run50b") / f"{stage}{tag}" / "results.json"
    log_lines: list = []
    result = {"lw600": "run50b", "stage": stage, "tag": tag, "cfg": cfg, "arms": arms, "games": [], "log": log_lines, "anchors": None,
              "render_check": None, "equality": None, "timing": None, "suite": None, "mechanical_stop": None}

    def log(msg):
        line = f"[{time.time() - t_start:7.1f}s] {msg}"
        print(line, flush=True)
        log_lines.append(line)

    def jd(o):
        return o.item() if hasattr(o, "item") else (o.tolist() if hasattr(o, "tolist") else str(o))

    def save():
        result["wall_s"] = time.time() - t_start
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = out_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(result, default=jd))
        os.replace(tmp, out_path)
        try:
            res_vol.commit()
        except Exception as e:  # noqa: BLE001
            print(f"res_vol.commit failed: {e!r}", flush=True)

    for v_ in (hf_vol, res_vol):
        try:
            v_.reload()
        except Exception as e:  # noqa: BLE001
            print(f"volume reload skipped: {e!r}", flush=True)
    P44 = P50._p44()
    R2, R4, R5, R9C, R9D, LLOP = P44._mods()
    for b_, ls_ in P50.NEW_BANDS.items():
        P44.BANDS.setdefault(b_, ls_)
    spec = R2.MODELS[P50.MODEL_KEY]
    wd = None
    if cfg.get("load_kill"):
        import threading

        def _kill():
            print("load watchdog: exiting", flush=True)
            os._exit(3)

        wd = threading.Timer(float(cfg["load_kill"]), _kill)
        wd.daemon = True
        wd.start()
    lm = LM(spec["model_id"])
    lens, lens_rev = R2._load_lens(*spec["jlens"])
    if wd is not None:
        wd.cancel()
    t_load = time.time() - t_start
    ops = LensOps(lm, lens, cache_layers=len(P44.LAYERS) + 2)
    dev, D, tok = lm.device, lm.d_model, lm.tok
    eos = {int(tok.eos_token_id), int(T.eot_token_id(lm))}
    pad_id = int(tok.pad_token_id)
    digit_ids = {d: R2._single_ids(lm, [str(d), " " + str(d)]) for d in range(1, 9)}
    result.update({"model_id": spec["model_id"], "lens_rev": lens_rev, "load_s": t_load, "eos": sorted(eos),
                   "digit_ids": {str(d): v for d, v in digit_ids.items()}, "digit_strs": {str(d): [tok.decode([x]) for x in v] for d, v in digit_ids.items()},
                   "versions": {"torch": torch.__version__, "transformers": transformers.__version__}})
    log(f"loaded ({t_load:.0f}s); stage {stage}{tag}; arms {arms}; digit ids {result['digit_strs']}")
    save()

    if cfg.get("anchors"):
        t0 = time.time()
        try:
            for n_ in P50.ANCHOR_ARMS:
                P44.SPEC[n_] = dict(P44.SPEC[n_], sets=["a_name"], text="none")
            cfg44 = {"tag": "_r50banchor", "parts": "B", "arms": list(P50.ANCHOR_ARMS), "text_parts": [], "t_max": 3000.0, "t_hard": 3000.0,
                     "keep_items": cfg["keep_items"], "hard": cfg.get("hard", [])}
            r44 = P44._run20(P50.MODEL_KEY, "run", cfg44, hf_vol, res_vol, preloaded={"lm": lm, "lens": (lens, lens_rev)})
            an = r44["anomia"]["a_name"]
            result["anchors"] = {"conds": {a_: {i: {"correct": o.get("correct"), "text": o.get("text")} for i, o in c.items()} for a_, c in an["conds"].items()},
                                 "les_idx": an["les_idx"], "errors": r44.get("errors"), "skipped": r44.get("skipped"), "seconds": time.time() - t0}
            for a_, c in an["conds"].items():
                log(f"anchor {a_}: {len(c)} items, NAME {np.mean([o.get('correct') for o in c.values()]):.3f}")
        except Exception as e:  # noqa: BLE001
            result["anchors"] = {"error": repr(e), "trace": traceback.format_exc()[-3000:]}
            log(f"anchors failed: {e!r}")
        torch.cuda.empty_cache()
        save()

    eng_arms = arms + [a_ for a_, _ in (cfg.get("timing") or []) if a_ not in arms]
    A = {arm: P50.arm_spec(P44, arm, cfg.get("alpha")) for arm in eng_arms}
    TX = R4.TEXT
    pool_tasks = json.load(open(P44.PATHS["pool"]))["tasks"]
    cand = [i for i, t in enumerate(pool_tasks) if t["split"] == "test" and 8 <= (t.get("n_tokens") or 0) <= TX["max_tok"]]
    pick = sorted(np.random.default_rng(TX["seed"]).choice(cand, min(TX["n"], len(cand)), replace=False).tolist())
    tc = [lm.chat(pool_tasks[i]["text"]) for i in pick]
    mu_layers = sorted({l for a in A.values() if a.get("band") for l in P44.BANDS[a["band"]]})
    ns = dict(vars(P44))
    MU: dict = {}
    ns.update({"np": np, "torch": torch, "dev": dev, "D": D, "lm": lm, "ops": ops, "R2": R2, "R4": R4, "R5": R5, "R9C": R9C, "R9D": R9D,
               "LLOP": LLOP, "S2": S2, "C": C, "Batch": Batch, "token_batches": token_batches, "pad_id": pad_id, "MU": MU, "JJ": {}})
    F = P50.nested_closures(P44.__file__, "_run20", P50.CLOSURES44, ns)
    if mu_layers:
        m_ = F["class_means"](tc, np.arange(len(tc)) % 2, TX["mt"], TX["mr"], mu_layers)
        MU["chat"] = {l: v.mean(0, keepdim=True).expand(2, 3, D).contiguous() for l, v in m_.items()}
        del m_
    result["means"] = {"n_texts": len(pick), "layers": mu_layers}
    G = {"lm": lm, "tok": tok, "eos": eos, "torch": torch, "C": C, "R2": R2, "EX_MODES": P44.EX_MODES, "make_edits": F["make_edits"],
         "batch_of": F["batch_of"], "digit_ids": digit_ids}
    FE = make_forced_engine_class(P50)
    ENG = {arm: FE(arm, A[arm], G, cfg.get("swm_open")) for arm in eng_arms}
    result["arm_specs"] = A
    S = P50.load_suite(P50.SUITE_REMOTE)
    ref = {"engine": None}
    P50.make_wrapper(S, ref)
    result["suite"] = {"commit": P50.SUITE_COMMIT, "stubs": S["stubs"], "loaded": S["loaded"], "loaded_hashes": S["loaded_hashes"], "hashes": S["hashes"]}
    log(f"suite loaded: {len(S['loaded'])} files; stubs {S['stubs']}")

    # rendering check, without the opening tag
    e0 = ENG[arms[0]]
    items0 = [json.loads(x) for x in open(P50.RAPM_REMOTE, encoding="utf-8").read().splitlines() if x.strip()]
    prompts = list(P50.RENDER_PROMPTS) + [S["rapm"].format_text_item_prompt({"question_grid": items0[0]["question_grid"], "options": items0[0]["options"]}, "mc")]
    rc = []
    for p_ in prompts:
        w = e0.render_ids([{"role": "user", "content": p_}])
        h = lm.encode([lm.chat(p_)]).ids[0].tolist()
        rc.append({"prompt": p_[:100], "n": len(w), "identical": w == h})
    wo = e0.render_open([{"role": "user", "content": prompts[0]}], "<answer>")
    result["render_check"] = {"rows": rc, "all_identical": all(r["identical"] for r in rc), "opened_tail": tok.decode(wo[-8:]),
                              "opened_tail_ids": wo[-8:], "opened_prefix_equal": wo[: len(lm.encode([lm.chat(prompts[0])]).ids[0])] == lm.encode([lm.chat(prompts[0])]).ids[0].tolist()}
    log(f"render check {[r['identical'] for r in rc]}; opened tail {result['render_check']['opened_tail']!r}")
    save()

    scratch = Path("/tmp/r50b_games")
    eval_full = P50.RAPM_REMOTE
    gi = [0]

    def game(test, arm, s, **kw):
        gi[0] += 1
        rec = run_game(S, ref, ENG[arm], test, s, str(scratch / f"{gi[0]:03d}_{arm}_{test}_g{s}"), **kw)
        rec["turn_stats"] = P50.turn_stats(rec["turns"])
        rec["peak_mem_gb"] = torch.cuda.max_memory_allocated() / 1e9
        m = rec.get("metrics") or {}
        brief = {k: m.get(k) for k in ("accuracy", "choice_accuracy", "categories", "score", "tokens_found", "repeat_rate", "not_found", "invalid", "format_errors") if k in m}
        log(f"{arm} {test} g{s} {rec['mode']}: {rec['status']} {rec['seconds']:.0f}s, turns {rec['turn_stats']['n_turns']}, peak {rec['peak_mem_gb']:.1f} GB, {brief}"
            + (f" [{rec['reason']}]" if rec["reason"] else ""))
        return rec

    if smoke:
        sm_items = "/tmp/r50b_rapm_smoke.json"
        Path(sm_items).write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in items0[:3]))
        e_i = ENG["INTACT"]
        # equality: free first, then forced on the same seed (the same cards while the answers agree)
        e_i.free = True
        rf = game("wcst", "INTACT", 0, wcst_trials=8, deadline=t_start + t_kill)
        e_i.free = False
        rq = game("wcst", "INTACT", 0, wcst_trials=8, deadline=t_start + t_kill)
        result["games"] += [rf, rq]

        def rows(r):
            k = [k for k in r["files"] if k.startswith("WCST/data/text/") and k.endswith(".json") and not any(x in k for x in ("_history", "_reasoning", "_usage"))]
            return r["files"][k[0]]["run_1"] if k else []

        fa, qa = [x.get("model_ans") for x in rows(rf)], [x.get("model_ans") for x in rows(rq)]
        fq, qq = [x.get("question") for x in rows(rf)], [x.get("question") for x in rows(rq)]
        result["equality"] = {"free": fa, "forced": qa, "same_cards": fq == qq, "n": len(fa), "pass": len(fa) == 8 and fa == qa and fq == qq,
                              "free_texts": [t["text"] for t in rf["turns"]], "forced_raw": [t.get("raw") for t in rq["turns"]]}
        log(f"equality: free {fa} forced {qa} -> {'pass' if result['equality']['pass'] else 'FAIL'}")
        save()
        if not result["equality"]["pass"]:
            result["mechanical_stop"] = {"reason": "forced choice differs from free answering on the first eight WCST trials"}
        else:
            result["games"].append(game("wcst", "HEAVY", 0, wcst_trials=8, deadline=t_start + t_kill))
            save()
            for t_ in ("rapm_mc", "rapm_gen"):
                result["games"].append(game(t_, "INTACT", 0, eval_data=sm_items, deadline=t_start + t_kill))
                save()
            if cfg.get("swm_open") in ("box", "paren"):
                e_i.max_turns = int(cfg.get("swm_smoke_turns", 10))
                result["games"].append(game("swm", "INTACT", 0, deadline=t_start + t_kill))
                e_i.max_turns = None
                save()
            # timing: one forced step against history length (single row), and one RAPM batch of 30 rows
            tim = []
            sysp = S["wcst"].wcst_prompt + "Answer only with your final answer.\n" + 'State your final answer using the template: "<answer>your answer</answer>"\n'
            turn_u = "Incorrect. Please try again.\nGiven: two blue circle\nOptions:\n1. one red circle\n2. two green triangle\n3. three blue star\n4. four yellow square"
            for arm_t, Ls in cfg.get("timing") or []:
                eng = ENG[arm_t]
                eng.new_game(None, 199)
                eng.test = "wcst"
                for L in Ls:
                    if time.time() - t_start > t_hard - 20:
                        break
                    msgs = [{"role": "system", "content": sysp}]
                    while True:
                        msgs += [{"role": "user", "content": turn_u}, {"role": "assistant", "content": "<answer>2</answer>"}]
                        sq = eng.render_open(msgs + [{"role": "user", "content": turn_u}], "<answer>")
                        if len(sq) >= L:
                            break
                    torch.cuda.reset_peak_memory_stats()
                    torch.cuda.synchronize()
                    t0 = time.time()
                    for _ in range(2):
                        eng.batch([sq], "one")
                    torch.cuda.synchronize()
                    tim.append({"arm": arm_t, "rows": 1, "T": len(sq), "sec_per_step": (time.time() - t0) / 2, "peak_gb": torch.cuda.max_memory_allocated() / 1e9})
                    log(f"timing {arm_t} T {len(sq)}: {tim[-1]['sec_per_step']:.3f} s/step, peak {tim[-1]['peak_gb']:.1f} GB")
            for arm_t in cfg.get("timing_rapm") or []:
                eng = ENG[arm_t]
                eng.new_game(None, 199)
                eng.test = "rapm_mc"
                seqs = [eng.render_open(m, "<answer>") for m in rapm_conversations(S, "mc", eval_full)]
                torch.cuda.reset_peak_memory_stats()
                torch.cuda.synchronize()
                t0 = time.time()
                eng.batch(seqs, "one")
                torch.cuda.synchronize()
                tim.append({"arm": arm_t, "rows": len(seqs), "T": sum(len(x) for x in seqs), "T_max": max(len(x) for x in seqs), "sec_per_step": time.time() - t0,
                            "peak_gb": torch.cuda.max_memory_allocated() / 1e9})
                log(f"timing RAPM batch {arm_t}: {len(seqs)} rows, {tim[-1]['T']} positions, {tim[-1]['sec_per_step']:.2f} s/step, peak {tim[-1]['peak_gb']:.1f} GB")
            result["timing"] = tim
    else:
        plan = []
        for arm in arms:
            plan.append(("rapm_mc", arm, 0))
            if arm in GEN_ARMS:
                plan.append(("rapm_gen", arm, 0))
        for t_ in ("swm", "wcst"):
            for s in range(3):
                for arm in arms:
                    if s < GAMES[arm]:
                        plan.append((t_, arm, s))
        result["plan"] = plan
        proj = cfg.get("proj") or {}
        seen: dict = {}
        for test, arm, s in plan:
            now = time.time() - t_start
            key = f"{arm}|{test}"
            p_ = max([float(proj.get(key, 0.0))] + seen.get(key, []))
            if now + p_ > t_hard:
                result["games"].append({"test": test, "arm": arm, "s": s, "status": "missing", "reason": f"time guard: projected {p_:.0f}s at {now:.0f}s > t_hard {t_hard:.0f}s",
                                        "turns": [], "files": {}, "metrics": None})
                log(f"{arm} {test} g{s}: not started (projected {p_:.0f}s at {now:.0f}s)")
                save()
                continue
            rec = game(test, arm, s, eval_data=eval_full, deadline=t_start + t_kill)
            rec["t_start_s"] = now
            result["games"].append(rec)
            if rec["status"] == "done":
                seen.setdefault(key, []).append(rec["seconds"])
            save()
            if rec["status"] == "crashed":
                result["mechanical_stop"] = {"game": [test, arm, s], "reason": rec["reason"]}
                log("mechanical failure: stopping this container")
                break
    result["done"] = True
    save()
    log(f"saved {out_path}, wall {result['wall_s'] / 60:.1f} min")
    return json.loads(json.dumps(result, default=jd))


# ======================================================================================== Modal app
SMOKE_TIMEOUT_S = int(os.environ.get("LW600_T50BS", "540"))
MODAL_TIMEOUT_S = int(os.environ.get("LW600_T50B", "1590"))
STARTUP_TIMEOUT_S = 90
if modal is not None:
    _P = P50._p44()
    app = modal.App(os.environ.get("LW600_APP50B", "lw600-r50b"))
    hf_vol = modal.Volume.from_name("jspace-hf-cache", create_if_missing=True)
    res_vol = modal.Volume.from_name("paperA-results", create_if_missing=True)
    V1 = WS / "references" / "jspace-preference-v1"
    image = (
        modal.Image.debian_slim(python_version="3.11")
        .apt_install("git")
        .pip_install("torch==2.15.0", "transformers==5.23.0", "huggingface_hub", "accelerate", "safetensors", "numpy", "scipy", "scikit-learn", "pyyaml")
        .pip_install("git+https://github.com/anthropics/jacobian-lens.git")
        .pip_install("wordfreq==3.1.1")
        .env({"HF_HOME": "/cache/hf", "TOKENIZERS_PARALLELISM": "false", "PYTHONPATH": "/root/src"})
        .add_local_dir(str(V1 / "src" / "jsp"), "/root/src/jsp")
        .add_local_file(str(WS / _P.POOL_REL), _P.PATHS["pool"])
    )
    for f_ in ("lesion_formats.py", "lesion_answers.py", "run16_mhanomia.py", "run19_ll_operator.py", "run20_chatmu.py", "lesion_anomia.py", "run9c_lesion.py",
               "run9d_lesion.py", "run44_probe.py", "run50_probe.py"):
        image = image.add_local_file(str(_HERE.parent / f_), f"{CODE}/{f_}")
    for f_ in ("anomia_items_v1.json", "run9a_fictional_v1.json", "run16_items_v1.json", "run20c_th_keep.json"):
        image = image.add_local_file(str(WS / "experiments" / "lw600" / "data" / f_), f"/root/lw600_items/{f_}")
    image = image.add_local_file(str(WS / P50.RAPM_REL), P50.RAPM_REMOTE).add_local_dir(str(WS / P50.SUITE_REL), P50.SUITE_REMOTE)
    SECRETS = [modal.Secret.from_name("huggingface-secret")]
    _KW = dict(image=image, gpu="H100", volumes={"/cache": hf_vol, "/results": res_vol}, secrets=SECRETS, startup_timeout=STARTUP_TIMEOUT_S,
               memory=98304, cpu=8, scaledown_window=2)

    @app.function(timeout=SMOKE_TIMEOUT_S, **_KW)
    def run50b_smoke(cfg_json: str = "{}") -> dict:
        out = _run50b("smoke", json.loads(cfg_json or "{}"), hf_vol, res_vol)
        out["modal_timeout_s"] = SMOKE_TIMEOUT_S
        return out

    @app.function(timeout=MODAL_TIMEOUT_S, **_KW)
    def run50b(cfg_json: str = "{}") -> dict:
        out = _run50b("run", json.loads(cfg_json or "{}"), hf_vol, res_vol)
        out["modal_timeout_s"] = MODAL_TIMEOUT_S
        return out
