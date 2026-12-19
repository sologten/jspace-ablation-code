"""lw600 Run 50: the NeuroCognition suite (WCST, SWM, text RAPM; arXiv 2603.02540, github.com/reggans/CognitiveEval at commit deb6ff9) on the
ablated Qwen3.6-27B. Pre-registration: LW600_prereg_run50.md (binding). Modal app lw600-r50 (env LW600_APP50); functions run50_smoke (the
smoke call) and run50 (production, one call per container).

The suite (references/cognitiveeval_deb6ff9/repo, unzipped from cognitiveeval_src.zip, not edited) runs unchanged: main.py's orchestrate()
is called with main.py's own command line (python3 main.py wcst|swm|rapm ... with the defaults, the stated new-token limits, and for RAPM
--mode text --eval_data <frozen items> --answer_mode mc|gen), so main.py maps the defaults to run_wcst / swm_main / run_text_rapm_evaluation
exactly as the command line does; the task loops, prompts, answer parsing, scoring and file writing are the suite's own.

Only the model client is replaced. R50ModelWrapper subclasses the suite's shared/model_wrapper.ModelWrapper and is put into the namespaces of
WCST.wcst, SWM.main, SWM.swm and RAPM.rapm_evaluation at run time. Its __init__ is the suite's (model_source "vllm", main.py's default), then
self.client is replaced by LocalChatClient. send_message, the message list, history truncation (truncate_history), init_chat, full_history,
usage_log / usage_totals, last_finish_reason are the suite's own code; the suite calls client.chat.completions.create(model, messages,
max_tokens, temperature=0.0, extra_body={"chat_template_kwargs": {"enable_thinking": False}}) and LocalChatClient answers it:
  render   lm.chat(last user turn, system=<system message>, history=<the turns between>), i.e. the tokenizer's chat template with the
           generation prompt and enable_thinking=False (jsp.lm.LM.chat, the harness's chat format), then lm.encode (the harness's encoding)
  generate Run 44's loop (run44_probe._run20.run_set) at batch one: for every new token the whole sequence so far is one batch
           (run44's batch_of), ex = C.clean_top_tokens(lm, b, R2.EK), edits from run44's make_edits for the arm, lm.next_logits(b, edits),
           greedy argmax; stop at an end-of-turn / eos id (run44's eos set) or at max_tokens (the suite's max_new_tokens = main.py's
           --max_tokens). No KV cache; nothing carried between steps or turns. The reply is tok.decode(new ids, skip_special_tokens=True)
           (run_set's decode) and is returned as message.content with finish_reason "stop" or "length"
make_edits, batch_of and class_means are compiled from run44_probe.py's own source (_run20's nested functions, unchanged; the project's
nested_closures method of run35/run27); the chat class means are computed as in _run20 (the 300 chat-wrapped texts, both folds averaged).
Arms (run44's A20 specs): INTACT clean; CONTROL mms|28-59|k10|chat with Run 49's alpha (results/lw600/run49_alpha.json); HEAVY jin|28-59;
LATE jin|48-59; EARLY jin|24-39; LIGHT jin|41-47; MEDIUM jin|36-52 (k 10, chat means); HEAVY-ZERO jz|28-59 (zero target). Bands that run44's
BANDS lacks are added to it at run time. mms seeds: make_edits' rule with stream 150 (WCST), 151 (SWM), 152 (RAPM mc), 153 (RAPM gen) and
bi = turn index in the game * 1000 + step.

Imports. The suite's packages are registered without running their __init__ files (those import the RL training environments: datasets,
trl); openai is replaced by a stub whose OpenAI() returns an object that refuses any use (no network); google, PIL and matplotlib are
stubbed only when the image lacks them (imported by WCST/wcst.py, WCST/image.py, SWM/image.py, wcst_analysis.py, swm_analysis.py; none is
used in text mode or by the scoring functions called here). huggingface_hub.login is imported by SWM and never called.

Seeds: game s of each test runs after random.seed(5000 + s) and numpy.random.seed(5000 + s) in every arm (the tasks use Python's random only).
Each game runs in its own scratch directory (cwd), with data/ created (SWM writes data/temp_history.json); every file it writes is collected.
Time guard: a game is not started if its projected time would pass t_hard; a game still running at t_kill is stopped (the client raises,
the suite's send_message returns None, the task ends) and recorded as missing. Results: /results/lw600/run50/<stage><tag>/results.json on
paperA-results after every game. Launcher run50_launch.py, analysis run50_analyze.py, CPU test run50_cputest.py.
"""
from __future__ import annotations

import contextlib
import hashlib
import importlib.util
import io
import json
import os
import random
import sys
import time
import traceback
import types
from pathlib import Path

try:
    import modal
except ImportError:
    modal = None

_HERE = Path(__file__).resolve()
WS = _HERE.parents[2] if len(_HERE.parents) >= 3 else _HERE.parent
CODE = "/root/lw600_code"
SUITE_REL = "references/cognitiveeval_deb6ff9/repo"
SUITE_REMOTE = "/root/cogeval/repo"
SUITE_COMMIT = "deb6ff9dd7f68d0c55579cb6b239eee3c535771e"
RAPM_REL = "experiments/lw600/data/run50_rapm_items_v1.json"
RAPM_REMOTE = "/root/lw600_items/run50_rapm_items_v1.json"
H100_USD_PER_HOUR = 3.95
MODEL_KEY = "qwen27"
SEED_BASE = 5000
MAXTOK = {"wcst": 16, "swm": 24, "rapm_mc": 16, "rapm_gen": 40}
STREAM = {"wcst": 150, "swm": 151, "rapm_mc": 152, "rapm_gen": 153}
NEW_BANDS = {"48-59": list(range(48, 60)), "24-39": list(range(24, 40)), "41-47": list(range(41, 48)), "36-52": list(range(36, 53))}
# arm -> run44 A20 arguments (mode, band, k, mu); CONTROL's alpha comes from cfg
ARMS50 = {
    "INTACT": ("clean", None, None, "chat"),
    "CONTROL": ("mms", "28-59", 10, "chat"),
    "HEAVY": ("jin", "28-59", 10, "chat"),
    "LATE": ("jin", "48-59", 10, "chat"),
    "EARLY": ("jin", "24-39", 10, "chat"),
    "LIGHT": ("jin", "41-47", 10, "chat"),
    "MEDIUM": ("jin", "36-52", 10, "chat"),
    "HEAVY-ZERO": ("jz", "28-59", 10, "chat"),
}
GAMES = {"INTACT": 3, "CONTROL": 3, "HEAVY": 3, "LATE": 3, "EARLY": 3, "LIGHT": 3, "MEDIUM": 3, "HEAVY-ZERO": 1}
ANCHOR_ARMS = ("clean", "jin|29-59|k10|chat", "jz|28-59|k10|zero")
CLOSURES44 = ("ci_of", "jj", "make_edits", "batch_of", "class_means")
RENDER_PROMPTS = ["What is 'the small pet that purrs and chases mice'? Answer with one word.", "Hello. What is 2 + 2?"]


# ======================================================================================== command lines (main.py's parser, its defaults)
def argv_of(test: str, eval_data: str | None = None, smoke: bool = False) -> list:
    """the main.py command line of one game: the defaults of `python3 main.py wcst|swm|rapm` with the stated new-token limits"""
    if test == "wcst":
        return ["main.py", "wcst", "--max_tokens", str(MAXTOK["wcst"])] + (["--max_trials", "6"] if smoke else [])
    if test == "swm":
        return ["main.py", "swm", "--max_tokens", str(MAXTOK["swm"])]
    if test in ("rapm_mc", "rapm_gen"):
        return ["main.py", "rapm", "--mode", "text", "--eval_data", str(eval_data), "--answer_mode", test.split("_")[1],
                "--max_tokens", str(MAXTOK[test])]
    raise KeyError(test)


# ======================================================================================== the suite: stubs and imports
class _Refuse:
    """stand-in for openai.OpenAI(): the suite's own API client is never used in Run 50 (no network)"""

    def __init__(self, **kw):
        self._r50_kwargs = sorted(kw)

    def __getattr__(self, name):
        raise RuntimeError(f"Run 50: the suite's own API client was used ({name}); only LocalChatClient may answer")


def _stub(name: str, **attrs):
    m = types.ModuleType(name)
    m.__dict__.update(attrs)
    m.__r50_stub__ = True
    sys.modules[name] = m
    return m


def _have(name: str) -> bool:
    if name in sys.modules and not getattr(sys.modules[name], "__r50_stub__", False):
        return True
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def install_stubs(cpu: bool = False) -> list:
    """stubs for modules the suite imports but Run 50 does not use; returns their names. cpu=True adds torch / transformers / huggingface_hub
    stand-ins for the CPU test (the container has the real ones)"""
    done = []
    _stub("openai", OpenAI=_Refuse)
    done.append("openai")
    if not _have("google"):
        _stub("google")
        done.append("google")
    if not _have("PIL"):
        pil = _stub("PIL")
        for sub in ("Image", "ImageOps", "ImageDraw", "ImageFont"):
            setattr(pil, sub, _stub("PIL." + sub))
        done.append("PIL")
    if not _have("matplotlib"):
        mpl = _stub("matplotlib")
        mpl.pyplot = _stub("matplotlib.pyplot")
        done.append("matplotlib")
    if cpu:
        if not _have("torch"):
            _stub("torch", cuda=types.SimpleNamespace(empty_cache=lambda: None))
            done.append("torch")
        if not _have("transformers"):
            _stub("transformers")
            done.append("transformers")
        if not _have("huggingface_hub"):
            def _no_login(*a, **k):
                raise RuntimeError("Run 50: huggingface_hub.login must not be called")

            _stub("huggingface_hub", login=_no_login)
            done.append("huggingface_hub")
    return done


def _load_file(name: str, path: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def suite_hashes(repo: str) -> dict:
    out = {}
    for p in sorted(Path(repo).rglob("*.py")):
        out[str(p.relative_to(repo))] = hashlib.sha256(p.read_bytes()).hexdigest()
    return out


def load_suite(repo: str, cpu: bool = False) -> dict:
    """import the suite's modules from the copy at repo (unchanged); package __init__ files are not run"""
    repo = str(Path(repo).resolve())
    stubs = install_stubs(cpu=cpu)
    for pkg in ("shared", "WCST", "SWM", "RAPM"):
        m = types.ModuleType(pkg)
        m.__path__ = [os.path.join(repo, pkg)]
        m.__r50_pkg__ = True
        sys.modules[pkg] = m
    if repo not in sys.path:
        sys.path.insert(0, repo)
    import importlib

    mw = importlib.import_module("shared.model_wrapper")
    wcst = importlib.import_module("WCST.wcst")
    swm_main = importlib.import_module("SWM.main")
    swm = importlib.import_module("SWM.swm")
    rapm = importlib.import_module("RAPM.rapm_evaluation")
    main = _load_file("cogeval_main", os.path.join(repo, "main.py"))
    if main.run_text_rapm_evaluation is None:
        raise RuntimeError("main.py could not import RAPM.rapm_evaluation")
    wa = _load_file("cogeval_wcst_analysis", os.path.join(repo, "wcst_analysis.py"))
    sa = _load_file("cogeval_swm_analysis", os.path.join(repo, "swm_analysis.py"))
    loaded = sorted({os.path.relpath(m.__file__, repo) for m in list(sys.modules.values())
                     if getattr(m, "__file__", None) and str(m.__file__).startswith(repo + os.sep)})
    hashes = suite_hashes(repo)
    return {"mw": mw, "wcst": wcst, "swm_main": swm_main, "swm": swm, "rapm": rapm, "main": main, "wa": wa, "sa": sa, "stubs": stubs,
            "loaded": loaded, "hashes": hashes, "loaded_hashes": {f: hashes.get(f) for f in loaded}, "repo": repo}


# ======================================================================================== the client and the wrapper
class TimeGuard(Exception):
    pass


class _O:
    def __init__(self, **kw):
        self.__dict__.update(kw)


class Engine:
    """generation backend of LocalChatClient. complete() logs every turn; subclasses implement _gen(messages, max_tokens) ->
    (text, stop, n_prompt, n_new, extra)"""

    def __init__(self, arm: str):
        self.arm = arm
        self.turns: list = []
        self.errors: list = []
        self.timeguard = False
        self.deadline = None
        self.stream = 0
        self.turn_i = 0

    def new_game(self, deadline=None, stream: int = 0):
        self.turns, self.errors, self.timeguard, self.deadline, self.stream, self.turn_i = [], [], False, deadline, int(stream), 0

    def check_deadline(self):
        if self.deadline is not None and time.time() > self.deadline:
            self.timeguard = True
            raise TimeGuard("Run 50 time guard (t_kill)")

    def complete(self, messages, max_tokens: int):
        t0 = time.time()
        try:
            self.check_deadline()
            text, stop, n_prompt, n_new, extra = self._gen(messages, int(max_tokens))
        except TimeGuard:
            raise
        except Exception as e:  # noqa: BLE001  recorded: a mechanical failure (the suite would swallow it and end the task)
            self.errors.append({"turn": self.turn_i, "error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()[-3000:]})
            raise
        rec = {"i": self.turn_i, "n_prompt": int(n_prompt), "n_new": int(n_new), "stop": stop, "sec": round(time.time() - t0, 3), "text": text}
        rec.update(extra or {})
        self.turns.append(rec)
        self.turn_i += 1
        return text, ("stop" if stop == "eos" else "length"), int(n_prompt), int(n_new)


class LocalChatClient:
    """answers the suite's client.chat.completions.create(...) (its vllm call) from an Engine"""

    def __init__(self, ref: dict):
        self.ref = ref
        self.chat = _O(completions=_O(create=self._create))

    def _create(self, *, model=None, messages=None, max_tokens=None, temperature=None, extra_body=None, stream=False, **kw):
        if stream or kw:
            raise RuntimeError(f"Run 50: unexpected client arguments stream={stream} {sorted(kw)}")
        if temperature != 0.0:
            raise RuntimeError(f"Run 50: temperature {temperature} (greedy only)")
        et = ((extra_body or {}).get("chat_template_kwargs") or {}).get("enable_thinking")
        if et is not False:
            raise RuntimeError(f"Run 50: enable_thinking {et!r} (thinking off only)")
        for m in messages:
            if not isinstance(m.get("content"), str) or m.get("role") not in ("system", "user", "assistant"):
                raise RuntimeError("Run 50: non-text message")
        text, fin, n_prompt, n_new = self.ref["engine"].complete(messages, int(max_tokens))
        usage = _O(prompt_tokens=n_prompt, completion_tokens=n_new, prompt_tokens_details=None, cost=None)
        return _O(choices=[_O(message=_O(content=text, reasoning=None), finish_reason=fin)], usage=usage)


def make_wrapper(S: dict, ref: dict):
    """R50ModelWrapper: the suite's ModelWrapper with its client replaced; installed in the task modules' namespaces"""
    Base = S["mw"].ModelWrapper

    class R50ModelWrapper(Base):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            if self.model_source != "vllm" or self.image_input:
                raise RuntimeError(f"Run 50: model_source {self.model_source}, image_input {self.image_input}")
            self.client = LocalChatClient(ref)

    for key in ("wcst", "swm_main", "swm", "rapm"):
        S[key].ModelWrapper = R50ModelWrapper
    S["wrapper_cls"] = R50ModelWrapper
    return R50ModelWrapper


# ======================================================================================== one game
def _collect(root: Path) -> dict:
    out = {}
    for p in sorted(root.rglob("*")):
        if p.is_file():
            rel = str(p.relative_to(root))
            raw = p.read_bytes()
            try:
                txt = raw.decode("utf-8")
            except UnicodeDecodeError:
                out[rel] = {"binary_sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw)}
                continue
            try:
                out[rel] = json.loads(txt) if rel.endswith(".json") else txt
            except json.JSONDecodeError:
                out[rel] = txt
    return out


def run_game(S: dict, ref: dict, engine: Engine, test: str, s: int, scratch: str, *, eval_data=None, smoke=False, deadline=None) -> dict:
    """one game (or one RAPM pass over the items) through main.py's orchestrate in its own scratch directory"""
    import numpy as np

    root = Path(scratch)
    root.mkdir(parents=True, exist_ok=False)
    (root / "data").mkdir()
    argv = argv_of(test, eval_data, smoke)
    ref["engine"] = engine
    engine.new_game(deadline, STREAM[test])
    old_argv, old_cwd = sys.argv, os.getcwd()
    buf = io.StringIO()
    err = None
    t0 = time.time()
    seed = SEED_BASE + int(s)
    try:
        os.chdir(root)
        sys.argv = list(argv)
        random.seed(seed)
        np.random.seed(seed)
        with contextlib.redirect_stdout(buf):
            S["main"].orchestrate()
    except BaseException as e:  # noqa: BLE001
        if isinstance(e, KeyboardInterrupt):
            raise
        err = {"error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()[-3000:]}
    finally:
        sys.argv = old_argv
        os.chdir(old_cwd)
    out = buf.getvalue()
    rec = {"test": test, "arm": engine.arm, "s": int(s), "seed": seed, "argv": argv, "seconds": round(time.time() - t0, 2), "turns": engine.turns,
           "engine_errors": engine.errors, "timeguard": engine.timeguard, "exception": err, "stdout_tail": out[-4000:],
           "files": _collect(root)}
    status, reason = "done", None
    if engine.timeguard:
        status, reason = "missing", "time guard (t_kill): the game was stopped"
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
        # SWM: swm_main's closing print divides by (guesses - invalid); with every answer invalid it raises after the files are written
        if test == "swm" and rec["metrics"] is not None and "ZeroDivisionError" in err["error"]:
            reason = "swm_main's closing summary raised ZeroDivisionError after saving (every guess invalid); files complete"
        else:
            status, reason = "crashed", "exception: " + err["error"]
    rec["status"], rec["reason"] = status, reason
    return rec


# ======================================================================================== per-game measures (the suite's scoring + the prereg's)
def _one(files: dict, pred):
    keys = [k for k in files if pred(k)]
    if len(keys) != 1:
        raise RuntimeError(f"expected one file, found {keys}")
    return keys[0], files[keys[0]]


def wcst_measures(rows: list, wa=None) -> dict:
    """WCST measures from the suite's saved rows (run_1)"""
    n = len(rows)
    correct = sum(1 for r in rows if r.get("correct"))
    # categories: rule blocks completed (num_correct 5 consecutive correct; the suite's completed_cat)
    cats, run_, prev_rule = 0, 0, None
    for r in rows:
        if r["rule"] != prev_rule:
            run_ = 0
            prev_rule = r["rule"]
        if r.get("correct"):
            run_ += 1
            if run_ == 5:
                cats += 1
        else:
            run_ = 0
    nf = sum(1 for r in rows if r.get("model_ans") is None)
    inv = sum(1 for r in rows if r.get("model_ans") is not None and str(r.get("model_ans")) not in ("1", "2", "3", "4"))
    rep_den = rep_num = 0
    for a, b in zip(rows[:-1], rows[1:]):
        if (not a.get("correct")) and a.get("model_ans") is not None and a.get("question") == b.get("question"):
            rep_den += 1
            if b.get("model_ans") is not None and str(b.get("model_ans")) == str(a.get("model_ans")):
                rep_num += 1
    out = {"n_trials": n, "n_correct": correct, "accuracy": correct / n if n else None, "categories": cats, "not_found": nf, "invalid": inv,
           "errors": n - correct, "format_errors": nf + inv, "repeat_den": rep_den, "repeat_num": rep_num,
           "repeat_rate": rep_num / rep_den if rep_den else None}
    if wa is not None:
        sc = wa.complete_score([rows], rule_requirement=5, has_background=False)
        out["suite"] = {k: float(v) for k, v in sc.items()}
    return out


def swm_measures(stats: dict, structured: list, sa=None, swm=None, n_boxes: int = 6) -> dict:
    out = {k: stats.get(k) for k in ("guesses", "worst_case_guesses", "illegal", "invalid", "repeated", "nobox", "valid", "finished_run")}
    oor = sum(1 for e in structured if e.get("status") == "valid" and isinstance(e.get("chosen_box"), int) and not 1 <= e["chosen_box"] <= n_boxes)
    found = sum(1 for e in structured if e.get("found") is True)
    out["out_of_range"] = oor
    out["errors"] = int(stats["illegal"]) + int(stats["repeated"]) + int(stats["nobox"]) + int(stats["invalid"])
    out["format_errors"] = int(stats["invalid"]) + int(stats["nobox"]) + oor
    den = stats["guesses"] - stats["invalid"]
    out["score_raw"] = (1 - (stats["illegal"] + stats["repeated"] + stats["nobox"]) / den) if den > 0 else None
    if sa is not None:
        out["score"] = float(sa.calculate_score(stats))
        tf, _ = sa.count_tokens_found_structured(structured)
        out["tokens_found"] = int(tf)
    else:
        out["score"] = out["score_raw"] if out["score_raw"] is not None else 0.0
        out["tokens_found"] = found
    if swm is not None and den > 0:
        out["score_swm_py"] = float(swm.score(stats))
    out["all_found"] = bool(out["tokens_found"] >= n_boxes)
    out["tokens_score"] = min(1.0, out["tokens_found"] / n_boxes)
    out["score_w_penalty"] = out["score"] * out["tokens_score"]
    return out


def rapm_measures(results: list, summary: dict, mode: str) -> dict:
    n = len(results)
    corr = [bool(r.get("is_correct")) for r in results]
    nf = [r.get("predicted_answer") in (None, "") for r in results]
    out = {"n": n, "n_correct": sum(corr), "accuracy": sum(corr) / n if n else None, "not_found": sum(nf), "errors": n - sum(corr),
           "format_errors": sum(1 for c, f in zip(corr, nf) if f and not c), "per_item": [int(c) for c in corr],
           "ids": [r.get("id") for r in results], "suite_summary": {k: summary.get(k) for k in ("total", "correct", "overall_accuracy", "failed_items")}}
    if mode == "gen":
        out["matches_gold"] = sum(1 for r in results if r.get("matches_gold"))
    return out


def game_metrics(S: dict, test: str, rec: dict) -> dict:
    f = rec["files"]
    if test == "wcst":
        k, d = _one(f, lambda k: k.startswith("WCST/data/text/") and k.endswith(".json") and not any(x in k for x in ("_history", "_reasoning", "_usage")))
        return wcst_measures(d["run_1"], S.get("wa"))
    if test == "swm":
        _, st = _one(f, lambda k: k.startswith("SWM/data/text/") and k.endswith("run_stats.json"))
        _, sh = _one(f, lambda k: k.startswith("SWM/data/text/") and k.endswith("run_structured_history.json"))
        return swm_measures(st["run_1"], sh["run_1"], S.get("sa"), S.get("swm"))
    mode = test.split("_")[1]
    _, res = _one(f, lambda k: k.startswith("rapm_data/") and k.endswith("_results.json"))
    _, summ = _one(f, lambda k: k.startswith("rapm_data/") and k.endswith("_summary.json"))
    return rapm_measures(res, summ, mode)


def turn_stats(turns: list) -> dict:
    n = len(turns)
    return {"n_turns": n, "n_eos": sum(1 for t in turns if t["stop"] == "eos"), "n_new_mean": (sum(t["n_new"] for t in turns) / n) if n else None,
            "sec": sum(t["sec"] for t in turns)}


# ======================================================================================== container side
def _p44():
    """run44_probe.py imported with Modal hidden (as run46 imports run34b)"""
    if "run44_probe_r50" in sys.modules:
        return sys.modules["run44_probe_r50"]
    p = f"{CODE}/run44_probe.py" if os.path.exists(f"{CODE}/run44_probe.py") else str(_HERE.parent / "run44_probe.py")
    real = sys.modules.get("modal")
    sys.modules["modal"] = None
    try:
        spec = importlib.util.spec_from_file_location("run44_probe_r50", p)
        mod = importlib.util.module_from_spec(spec)
        sys.modules["run44_probe_r50"] = mod
        spec.loader.exec_module(mod)
    finally:
        if real is not None:
            sys.modules["modal"] = real
        else:
            sys.modules.pop("modal", None)
    return mod


def free_globals(fn) -> set:
    """the names a function, and every function or comprehension nested in it, loads as globals (run27_probe.free_globals)"""
    import dis

    out, todo = set(), [fn.__code__]
    while todo:
        co = todo.pop()
        out |= {ins.argval for ins in dis.get_instructions(co) if ins.opname in ("LOAD_GLOBAL", "LOAD_NAME")}
        todo.extend(c for c in co.co_consts if hasattr(c, "co_code"))
    return out


def nested_closures(path, outer: str, names, ns: dict) -> dict:
    """run35_probe.nested_closures: compile the named functions defined directly inside `outer` of the file at path, from its own source,
    unchanged (with its 'from __future__ import annotations'), into ns; every free name must be in ns or a builtin"""
    import __future__
    import ast
    import builtins

    p = Path(path)
    tree = ast.parse(p.read_text())
    f = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == outer)
    defs = {n.name: n for n in f.body if isinstance(n, ast.FunctionDef)}
    missing = [x for x in names if x not in defs]
    if missing:
        raise RuntimeError(f"{p.name}:{outer} defines no {missing}")
    code = compile(ast.Module(body=[defs[x] for x in names], type_ignores=[]), str(p), "exec", flags=__future__.annotations.compiler_flag, dont_inherit=True)
    exec(code, ns)
    free = set().union(*(free_globals(ns[x]) for x in names))
    unbound = sorted(x for x in free if x not in ns and not hasattr(builtins, x))
    if unbound:
        raise RuntimeError(f"{p.name}:{outer}'s functions need names this run does not provide: {unbound}")
    return {x: ns[x] for x in names}


def arm_spec(P44, arm: str, alpha=None) -> dict:
    mode, band, k, mu = ARMS50[arm]
    if mode == "clean":
        a = P44.A20("clean")
        a["mu"] = "chat"
    else:
        a = P44.A20(mode, band, k, mu, alpha=(float(alpha) if mode == "mms" else None))
    if mode == "mms" and alpha is None:
        raise RuntimeError("CONTROL needs Run 49's alpha (cfg alpha)")
    a["r50_arm"] = arm
    return a


class GpuEngine(Engine):
    def __init__(self, arm: str, a: dict, G: dict):
        super().__init__(arm)
        self.a, self.G = a, G

    def render_ids(self, messages) -> list:
        lm = self.G["lm"]
        sys_ = messages[0]["content"] if messages and messages[0]["role"] == "system" else None
        rest = list(messages[1:] if sys_ is not None else messages)
        if not rest or rest[-1]["role"] != "user":
            raise RuntimeError("Run 50: the last message is not a user turn")
        hist = [{"role": m["role"], "content": m["content"]} for m in rest[:-1]]
        s = lm.chat(rest[-1]["content"], system=sys_, history=hist or None)
        return lm.encode([s]).ids[0].tolist()

    def step(self, seq: list, step: int, stats=None) -> int:
        G = self.G
        b = G["batch_of"]([0], {0: seq})
        if self.a["mode"] == "clean":
            eds = []
        else:
            ex = G["C"].clean_top_tokens(G["lm"], b, G["R2"].EK) if self.a["mode"] in G["EX_MODES"] else None
            eds = G["make_edits"](self.a, {"fold": [0]}, b, [0], self.stream, self.turn_i * 1000 + step, stats, ex)
        lg, _ = G["lm"].next_logits(b, edits=eds)
        nxt = int(lg.float()[0].argmax())
        del b, lg
        return nxt

    def _gen(self, messages, max_tokens: int):
        import numpy as np

        G = self.G
        seq = self.render_ids(messages)
        start = len(seq)
        why, rm = "max", None
        for step in range(max_tokens):
            self.check_deadline()
            st = {} if step == 0 and self.a["mode"] != "clean" else None
            nxt = self.step(seq, step, st)
            if st:
                rm = float(np.mean([float(np.mean(v)) for v in st.values() if v]))
            if nxt in G["eos"]:
                why = "eos"
                break
            seq.append(nxt)
        G["torch"].cuda.empty_cache()
        text = G["tok"].decode(seq[start:], skip_special_tokens=True)
        return text, why, start, len(seq) - start, {"rm": rm}


def _run50(stage: str, cfg: dict, hf_vol, res_vol) -> dict:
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
    out_path = Path("/results/lw600/run50") / f"{stage}{tag}" / "results.json"
    log_lines: list = []
    result = {"lw600": "run50", "stage": stage, "tag": tag, "cfg": cfg, "arms": arms, "games": [], "log": log_lines, "anchors": None,
              "render_check": None, "timing": None, "suite": None, "skipped": [], "mechanical_stop": None}

    def log(msg: str) -> None:
        line = f"[{time.time() - t_start:7.1f}s] {msg}"
        print(line, flush=True)
        log_lines.append(line)

    def save() -> None:
        result["wall_s"] = time.time() - t_start
        result["usd_est"] = result["wall_s"] / 3600 * H100_USD_PER_HOUR
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = out_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(result, default=lambda o: o.item() if hasattr(o, "item") else (o.tolist() if hasattr(o, "tolist") else str(o))))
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
    P44 = _p44()
    R2, R4, R5, R9C, R9D, LLOP = P44._mods()
    for b_, ls_ in NEW_BANDS.items():
        P44.BANDS.setdefault(b_, ls_)
        if P44.BANDS[b_] != ls_:
            raise RuntimeError(f"band {b_} differs in run44_probe")
    spec = R2.MODELS[MODEL_KEY]
    wd = None
    if cfg.get("load_kill"):
        import threading

        def _kill():
            print(f"load watchdog: model load exceeded {cfg['load_kill']}s, exiting", flush=True)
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
    dev, D = lm.device, lm.d_model
    tok = lm.tok
    eos = {int(tok.eos_token_id), int(T.eot_token_id(lm))}
    pad_id = int(tok.pad_token_id)
    result.update({"model_id": spec["model_id"], "lens_rev": lens_rev, "load_s": t_load, "d_model": int(D), "n_layers": int(lm.n_layers),
                   "versions": {"torch": torch.__version__, "transformers": transformers.__version__}, "eos": sorted(eos)})
    log(f"loaded {spec['model_id']} lens {lens_rev} ({t_load:.0f}s); stage {stage}{tag}; arms {arms}")
    save()

    # ------------------------------------------------------------------ anchors (smoke): run44's _run20 itself, a_name only, three arms
    if cfg.get("anchors"):
        t0 = time.time()
        try:
            for n_ in ANCHOR_ARMS:
                P44.SPEC[n_] = dict(P44.SPEC[n_], sets=["a_name"], text="none")
            cfg44 = {"tag": "_r50anchor", "parts": "B", "arms": list(ANCHOR_ARMS), "text_parts": [], "t_max": 3000.0, "t_hard": 3000.0,
                     "keep_items": cfg["keep_items"], "hard": cfg.get("hard", [])}
            r44 = P44._run20(MODEL_KEY, "run", cfg44, hf_vol, res_vol, preloaded={"lm": lm, "lens": (lens, lens_rev)})
            an = r44["anomia"]["a_name"]
            result["anchors"] = {"conds": {a_: {i: {"correct": o.get("correct"), "text": o.get("text")} for i, o in c.items()}
                                           for a_, c in an["conds"].items()}, "les_idx": an["les_idx"], "n_rows": len(an["rows"]),
                                 "items": r44.get("items"), "errors": r44.get("errors"), "skipped": r44.get("skipped"), "seconds": time.time() - t0,
                                 "log": r44.get("log", [])[-20:]}
            for a_, c in an["conds"].items():
                v = [o.get("correct") for o in c.values()]
                log(f"anchor {a_}: {len(v)} items, NAME {np.mean(v):.3f}")
        except Exception as e:  # noqa: BLE001
            result["anchors"] = {"error": repr(e), "trace": traceback.format_exc()[-3000:]}
            log(f"anchors failed: {e!r}")
        torch.cuda.empty_cache()
        save()

    # ------------------------------------------------------------------ chat class means (_run20's block), closures from run44's source
    eng_arms = arms + [a_ for a_, _ in (cfg.get("timing") or []) if a_ not in arms]
    A = {arm: arm_spec(P44, arm, cfg.get("alpha")) for arm in eng_arms}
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
    F = nested_closures(P44.__file__, "_run20", CLOSURES44, ns)
    t0 = time.time()
    if mu_layers:
        m_ = F["class_means"](tc, np.arange(len(tc)) % 2, TX["mt"], TX["mr"], mu_layers)
        MU["chat"] = {l: v.mean(0, keepdim=True).expand(2, 3, D).contiguous() for l, v in m_.items()}
        del m_
    result["means"] = {"n_texts": len(pick), "layers": mu_layers, "seconds": time.time() - t0}
    log(f"chat means of {len(pick)} texts at layers {mu_layers[:1]}..{mu_layers[-1:]} ({time.time() - t0:.0f}s)")
    G = {"lm": lm, "tok": tok, "eos": eos, "torch": torch, "C": C, "R2": R2, "EX_MODES": P44.EX_MODES, "make_edits": F["make_edits"],
         "batch_of": F["batch_of"]}
    ENG = {arm: GpuEngine(arm, A[arm], G) for arm in eng_arms}
    result["arm_specs"] = A

    # ------------------------------------------------------------------ the suite
    S = load_suite(SUITE_REMOTE)
    ref = {"engine": None}
    make_wrapper(S, ref)
    result["suite"] = {"commit": SUITE_COMMIT, "stubs": S["stubs"], "loaded": S["loaded"], "loaded_hashes": S["loaded_hashes"], "hashes": S["hashes"]}
    log(f"suite loaded: {len(S['loaded'])} files from the copy; stubs {S['stubs']}")

    # ------------------------------------------------------------------ rendering check (single turn, no system message)
    rc = []
    e0 = ENG[arms[0]]
    items0 = [json.loads(x) for x in open(RAPM_REMOTE, encoding="utf-8").read().splitlines() if x.strip()]
    prompts = list(RENDER_PROMPTS) + [S["rapm"].format_text_item_prompt({"question_grid": items0[0]["question_grid"], "options": items0[0]["options"]}, "mc")]
    for p_ in prompts:
        w = e0.render_ids([{"role": "user", "content": p_}])
        h = lm.encode([lm.chat(p_)]).ids[0].tolist()
        rc.append({"prompt": p_[:120], "n_wrapper": len(w), "n_harness": len(h), "identical": w == h})
    result["render_check"] = {"rows": rc, "all_identical": all(r["identical"] for r in rc),
                              "example": tok.decode(e0.render_ids([{"role": "user", "content": prompts[0]}]))}
    log(f"render check: {[r['identical'] for r in rc]}")
    save()

    # ------------------------------------------------------------------ plan
    eval_full = RAPM_REMOTE
    if smoke:
        eval_full = "/tmp/r50_rapm_smoke.json"
        Path(eval_full).write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in items0[: int(cfg.get("rapm_smoke_n", 3))]))
    plan = []
    if smoke:
        for arm in arms:
            plan += [("rapm_mc", arm, 0), ("rapm_gen", arm, 0)]
        for arm in arms:
            plan.append(("wcst", arm, 0))
        plan.append(("swm", arms[0], 0))
    else:
        for arm in arms:
            plan += [("rapm_mc", arm, 0), ("rapm_gen", arm, 0)]
        for t_ in ("swm", "wcst"):
            for s in range(3):
                for arm in arms:
                    if s < GAMES[arm]:
                        plan.append((t_, arm, s))
    result["plan"] = plan
    proj = cfg.get("proj") or {}
    seen: dict = {}
    scratch = Path("/tmp/r50_games")
    for gi, (test, arm, s) in enumerate(plan):
        now = time.time() - t_start
        key = f"{arm}|{test}"
        p_ = max([float(proj.get(key, 0.0))] + seen.get(key, []))
        if smoke and test == "swm":
            deadline = t_start + min(t_kill, now + float(cfg.get("swm_smoke_s", 150)))
        else:
            deadline = t_start + t_kill
        if now + p_ > t_hard:
            result["games"].append({"test": test, "arm": arm, "s": s, "status": "missing", "reason": f"time guard: projected {p_:.0f}s at {now:.0f}s > t_hard {t_hard:.0f}s",
                                    "turns": [], "files": {}, "metrics": None})
            log(f"{arm} {test} g{s}: not started (projected {p_:.0f}s at {now:.0f}s)")
            save()
            continue
        rec = run_game(S, ref, ENG[arm], test, s, str(scratch / f"{gi:02d}_{arm}_{test}_g{s}"), eval_data=eval_full, smoke=smoke, deadline=deadline)
        rec["t_start_s"] = now
        rec["turn_stats"] = turn_stats(rec["turns"])
        rec["peak_mem_gb"] = torch.cuda.max_memory_allocated() / 1e9
        result["games"].append(rec)
        if rec["status"] == "done":
            seen.setdefault(key, []).append(rec["seconds"])
        m = rec.get("metrics") or {}
        brief = {k: m.get(k) for k in ("accuracy", "categories", "score", "tokens_found", "repeat_rate", "not_found", "format_errors") if k in m}
        log(f"{arm} {test} g{s}: {rec['status']} {rec['seconds']:.0f}s, turns {rec['turn_stats']['n_turns']} (eos {rec['turn_stats']['n_eos']}), "
            f"peak {rec['peak_mem_gb']:.1f} GB, {brief}" + (f" [{rec['reason']}]" if rec["reason"] else ""))
        save()
        if rec["status"] == "crashed":
            result["mechanical_stop"] = {"game": [test, arm, s], "reason": rec["reason"]}
            log("mechanical failure: stopping this container")
            break

    # ------------------------------------------------------------------ smoke: seconds per step against sequence length, peak memory
    if smoke and not result["mechanical_stop"] and cfg.get("timing"):
        tim = []
        sysp = S["wcst"].wcst_prompt + "Answer only with your final answer.\n" + 'State your final answer using the template: "<answer>your answer</answer>"\n'
        turn_u = ("Incorrect. Please try again.\nGiven: two blue circles\nOptions:\n1. one red circle\n2. two green triangle\n3. three blue star\n"
                  "4. four yellow square")
        for arm_t, Ls in cfg["timing"]:
            eng = ENG[arm_t]
            eng.new_game(None, 199)
            for L in Ls:
                if time.time() - t_start > t_hard - 30:
                    break
                msgs = [{"role": "system", "content": sysp}]
                while True:
                    msgs += [{"role": "user", "content": turn_u}, {"role": "assistant", "content": "<answer>2</answer>"}]
                    ids = eng.render_ids(msgs + [{"role": "user", "content": turn_u}])
                    if len(ids) >= L:
                        break
                torch.cuda.reset_peak_memory_stats()
                torch.cuda.synchronize()
                t0 = time.time()
                for st_ in range(2):
                    eng.step(list(ids), st_)
                torch.cuda.synchronize()
                sec = (time.time() - t0) / 2
                tim.append({"arm": arm_t, "T": len(ids), "sec_per_step": sec, "peak_gb": torch.cuda.max_memory_allocated() / 1e9})
                log(f"timing {arm_t} T {len(ids)}: {sec:.3f} s/step, peak {tim[-1]['peak_gb']:.1f} GB")
                torch.cuda.empty_cache()
                save()
        result["timing"] = tim
    result["done"] = True
    save()
    log(f"saved {out_path}, wall {result['wall_s'] / 60:.1f} min, usd est {result['usd_est']:.2f}")
    return json.loads(json.dumps(result, default=lambda o: o.item() if hasattr(o, "item") else (o.tolist() if hasattr(o, "tolist") else str(o))))


# ======================================================================================== Modal app
SMOKE_TIMEOUT_S = int(os.environ.get("LW600_T50S", "840"))
MODAL_TIMEOUT_S = int(os.environ.get("LW600_T50", "2020"))
STARTUP_TIMEOUT_S = 90
if modal is not None:
    _P = _p44()
    app = modal.App(os.environ.get("LW600_APP50", "lw600-r50"))
    hf_vol = modal.Volume.from_name("jspace-hf-cache", create_if_missing=True)
    res_vol = modal.Volume.from_name("paperA-results", create_if_missing=True)
    V1 = WS / "references" / "jspace-preference-v1"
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
        .add_local_file(str(WS / _P.POOL_REL), _P.PATHS["pool"])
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
        .add_local_file(str(WS / RAPM_REL), RAPM_REMOTE)
        .add_local_dir(str(WS / SUITE_REL), SUITE_REMOTE)
    )
    SECRETS = [modal.Secret.from_name("huggingface-secret")]
    _KW = dict(image=image, gpu="H100", volumes={"/cache": hf_vol, "/results": res_vol}, secrets=SECRETS, startup_timeout=STARTUP_TIMEOUT_S,
               memory=98304, cpu=8, scaledown_window=2)

    @app.function(timeout=SMOKE_TIMEOUT_S, **_KW)
    def run50_smoke(cfg_json: str = "{}") -> dict:
        """Run 50 smoke: anchors, rendering check, short games, timing"""
        out = _run50("smoke", json.loads(cfg_json or "{}"), hf_vol, res_vol)
        out["modal_timeout_s"] = SMOKE_TIMEOUT_S
        return out

    @app.function(timeout=MODAL_TIMEOUT_S, **_KW)
    def run50(cfg_json: str = "{}") -> dict:
        """Run 50 production: one container, the arms in cfg"""
        out = _run50("run", json.loads(cfg_json or "{}"), hf_vol, res_vol)
        out["modal_timeout_s"] = MODAL_TIMEOUT_S
        return out
