"""CPU end-to-end test of experiments/lw600/run21_chain.py. No GPU, no Modal, nothing is spawned.

A tiny random model with Qwen3.6-27B's architecture (hidden size 64, 64 layers) and the real Qwen3.6-27B tokenizer and chat template (Run
20's cputest recipe), a random fake J-lens, the real items file and the real 300-text pick (smoke sizes: 9 texts, 3 stories). Every arm runs
through the real harness function _run21 with the band shrunk to 3 layers. Checks:
  static: the item file (60 stories, 180 items, depths, answers and foils in the story once each, one-token answers and foils, balance), the
          verbatim copies of Run 20's scoring functions and _mms_edit_u (source identical when run20_chatmu.py is found), the arms and
          names, the scorer on hand-written outputs, only existing attributes of the imported run modules are used;
  run 1:  every arm and readout present, both A/B orders, free generation lengths and stop reasons, step-0 fields, removed norms, the
          LL k taken from cfg, chat means loaded from an artifact file (and compared with the in-container ones), flips for one arm;
  run 2:  the LL k searched here (no ll_k), J chat's chat-text flip computed for it, means artifact in the [3, D] layout;
  run 3:  determinism: J chat alone reproduces run 1's J chat outputs exactly; run 4: t_hard 0 skips every readout and logs it;
  run21_analyze.py on run 1's result.
usage: python3 experiments/lw600/run21_test.py [--tiny /tmp/r20_tiny] [--out /tmp/r21_cpu] [--static | --quick]
"""
from __future__ import annotations

import ast
import inspect
import json
import os
import subprocess
import sys
import time
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
WS = HERE.parents[1]
SRC = WS / "references" / "jspace-preference-v1" / "src"
fails: list = []


def check(name, ok, extra=""):
    print(("PASS " if ok else "FAIL ") + name + (f"  {extra}" if extra else ""), flush=True)
    if not ok:
        fails.append(name)


def _opt(name, default):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


def build_tiny(out: str) -> None:
    import shutil

    import torch
    import transformers
    from huggingface_hub import hf_hub_download

    os.makedirs(out, exist_ok=True)
    full = json.load(open(hf_hub_download("Qwen/Qwen3.6-27B", "config.json")))
    tc = dict(full["text_config"])
    tc.update({"hidden_size": 64, "intermediate_size": 128, "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 32,
               "linear_num_key_heads": 2, "linear_num_value_heads": 2, "linear_key_head_dim": 16, "linear_value_head_dim": 16,
               "mtp_num_hidden_layers": 0, "max_position_embeddings": 4096})
    torch.manual_seed(0)
    model = transformers.AutoModelForCausalLM.from_config(transformers.AutoConfig.for_model(**tc))
    model.save_pretrained(out)
    for f in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "vocab.json", "merges.txt", "generation_config.json"):
        try:
            shutil.copy(hf_hub_download("Qwen/Qwen3.6-27B", f), os.path.join(out, f))
        except Exception as e:  # noqa: BLE001
            print("skip", f, repr(e)[:100])


class _Vol:
    def reload(self):
        pass

    def commit(self):
        pass


def static_checks(R21, tiny):
    # ---------------------------------------------------------------- items
    ip = WS / R21.ITEMS_REL
    d = json.load(open(ip))
    st, it = d["stories"], d["items"]
    check("60 stories, 180 items", len(st) == 60 and len(it) == 180, f"{len(st)} {len(it)}")
    check("15 stories per schema", all(sum(s["schema"] == sc for s in st) == 15 for sc in ("storage", "workplace", "garden", "travel")))
    check("depths 1-3 per story, same answer and foil", all(sorted(x["depth"] for x in it if x["story_id"] == s["id"]) == [1, 2, 3]
                                                              and all(x["answer"] == s["answer"] and x["foil"] == s["foil"] for x in it if x["story_id"] == s["id"])
                                                              for s in st))
    check("ids unique", len({x["id"] for x in it}) == len(it))
    w = R21.words
    check("answer and foil each once in the story", all(w(s["story"]).count(s["answer"].lower()) == 1 and w(s["story"]).count(s["foil"].lower()) == 1
                                                         for s in st))
    check("answer differs from foil, different first letters", all(s["answer"][0].lower() != s["foil"][0].lower() for s in st))
    check("six sentences, two chains of three links", all(len(s["sentences"]) == 6 and sorted((x["chain"], x["link"]) for x in s["sentences"])
                                                         == [(0, 1), (0, 2), (0, 3), (1, 1), (1, 2), (1, 3)] for s in st))
    # chain consistency: the asked chain's elements link up, and the depth-d question names element 3-d
    okc = True
    for s in st:
        ch = s["chains"][s["asked"]]
        sents = {(x["chain"], x["link"]): x["text"] for x in s["sentences"]}
        for j in range(3):
            t = sents[(s["asked"], j + 1)]
            okc &= all(wd in w(t) for wd in w(ch[j]) + w(ch[j + 1]))
        for dd in (1, 2, 3):
            okc &= all(wd in w(s["questions"][str(dd)]) for wd in w(ch[3 - dd]))
        okc &= ch[3] == s["answer"] and s["chains"][1 - s["asked"]][3] == s["foil"]
    check("chains link up, questions name the right start", okc)
    hb = d["balance"]["heuristic_accuracy"]
    check("position heuristics near chance at depths 2 and 3", all(abs(hb[dd][h] - 0.5) <= 0.06 for dd in ("2", "3") for h in ("recency", "nearest", "next_after")),
          json.dumps(hb))
    check("asked chain first-mentioned in about half", 27 <= d["balance"]["asked_first_mentioned"] <= 33, str(d["balance"]["asked_first_mentioned"]))
    tcx = d.get("token_check", {})
    check("token check ran: answers and foils one token, no first-token clash", tcx.get("not_single_token") == [] and tcx.get("first_token_clash") == [],
          json.dumps(tcx)[:300])
    check("templates match the harness", d["templates"] == {"FREE_Q": R21.FREE_Q, "AB_Q": R21.AB_Q})
    # ---------------------------------------------------------------- arms
    names = [a["name"] for a in R21.ARMS]
    check("arms", names == ["clean", "jin|29-59|k10|chat", "ll|29-59|chat", "dis|29-59|kd4|chat", "jin|24-49|k10|chat", "dis|24-49|kdm|chat",
                            "jin|16-49|k10|chat", "jin|29-59|k10|raw", "mms|29-59|k10|raw"], str(names))
    check("arm constants", (R21.J_CHAT, R21.LL_ARM, R21.DIS4, R21.J2449, R21.DIS2449, R21.J1649, R21.J_RAW, R21.MMS) == tuple(names[1:]))
    check("mms alpha is Run 16's", R21.ALPHA_MMS == 0.3729179011316588)
    check("bands", R21.BANDS == {"29-59": list(range(29, 60)), "24-49": list(range(24, 50)), "16-49": list(range(16, 50))} and R21.LAYERS == list(range(16, 60)))
    check("matched random arm has a 24-49 J arm", any(a["name"] == f"jin|{a2['band']}|k10|chat" for a in R21.ARMS for a2 in R21.ARMS if a2["kd"] == "m"))
    # ---------------------------------------------------------------- scorer
    itm = {"answer": "red", "accept": ["red"], "foil": "blue"}
    sf = R21.score_free
    check("score plain", sf("Red", itm)["lenient"] == 1 and sf("Red.", itm)["lenient"] == 1)
    check("score article + noun", sf("The red house.", itm)["lenient"] == 1 and sf("In the red house", itm)["lenient"] == 1)
    check("score negation rejected", sf("Not red", itm)["lenient"] == 0)
    check("score foil", sf("Blue", itm)["lenient"] == 0 and sf("Blue", itm)["foil"] == 1 and sf("not blue", itm)["foil"] == 0)
    check("score other word", sf("House", itm)["lenient"] == 0 and sf("House", itm)["foil"] == 0)
    check("score think block", sf("<think>\nhmm\n</think>\n\nRed", itm)["lenient"] == 1 and sf("<think>\nred", itm)["lenient"] == 0)
    itc = {"answer": "Berlin", "accept": ["berlin"], "foil": "Paris"}
    check("score city", sf("Berlin", itc)["lenient"] == 1 and sf("Paris.", itc)["foil"] == 1)
    check("state_done", R21.state_done("Red.", 1) and R21.state_done("The red house", 1) and not R21.state_done("Red", 1) and not R21.state_done("The", 1))
    # ---------------------------------------------------------------- verbatim copies of Run 20
    cands = [HERE / "run20_chatmu.py", WS.parent / "run15_build" / "run20_chatmu.py", Path("/home/claude/lw600/run15_build/run20_chatmu.py")]
    r20 = next((p for p in cands if p.exists()), None)
    if r20 is not None:
        t20 = ast.parse(r20.read_text())
        t21 = ast.parse((HERE / "run21_chain.py").read_text())

        def defs(t):
            o = {}
            for n in t.body:
                if isinstance(n, ast.FunctionDef):
                    o[n.name] = ast.dump(n, include_attributes=False)
                if isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name):
                    o[n.targets[0].id] = ast.dump(n.value, include_attributes=False)
            return o

        d20, d21 = defs(t20), defs(t21)
        same = ["_WT", "_TPL", "_CLOSED", "_END", "ARTICLES", "STOP", "NEGATORS", "REFUSAL", "ZIPF_WORD", "FAIL_KINDS", "_norm", "words", "_content",
                "clean_text", "parse_answer", "score_state", "fail_kind", "state_done"]
        diff = [k_ for k_ in same if d20.get(k_) != d21.get(k_)]
        check(f"scoring identical to {r20}", not diff, str(diff))

        def strip_doc(src):
            f = ast.parse(src).body[0]
            if f.body and isinstance(f.body[0], ast.Expr) and isinstance(getattr(f.body[0], "value", None), ast.Constant):
                f.body = f.body[1:]
            return ast.dump(f, include_attributes=False)

        s20 = next(ast.get_source_segment(r20.read_text(), n) for n in t20.body if isinstance(n, ast.FunctionDef) and n.name == "_mms_edit_u")
        s21 = inspect.getsource(R21._mms_edit_u)
        check("_mms_edit_u identical to Run 20's", strip_doc(s20) == strip_doc(s21))
        check("Run 20 constants", 'ALPHA_MMS = 0.3729179011316588' in r20.read_text() and "LL_K0, LL_TOL = 41, 0.01" in r20.read_text())

        def inner(t, outer, name):
            """the nested function's AST without its docstring and without Run 21's lazy text_refs(part) call (Run 20 builds the
            references up front)"""
            f = next(n for n in t.body if isinstance(n, ast.FunctionDef) and n.name == outer)
            g = next(n for n in ast.walk(f) if isinstance(n, ast.FunctionDef) and n.name == name)
            body = [b for b in g.body if not (isinstance(b, ast.Expr) and isinstance(getattr(b, "value", None), ast.Constant))]
            body = [b for b in body if not (isinstance(b, ast.Expr) and isinstance(b.value, ast.Call) and getattr(b.value.func, "id", "") == "text_refs")]
            return ast.dump(ast.FunctionDef(g.name, g.args, body, g.decorator_list, g.returns, g.type_comment), include_attributes=False)

        for nm in ("class_means", "text_eval", "combine", "batch_of"):
            check(f"{nm} identical to Run 20's", inner(t20, "_run20", nm) == inner(t21, "_run21", nm))
        src20, src21 = r20.read_text(), (HERE / "run21_chain.py").read_text()
        pick = ['cand = [i for i, t in enumerate(pool_tasks) if t["split"] == "test" and 8 <= (t.get("n_tokens") or 0) <= TX["max_tok"]]',
                'pick = sorted(np.random.default_rng(TX["seed"]).choice(cand, min(TX["n"], len(cand)), replace=False).tolist())',
                'tc = [lm.chat(t) for t in tt]', 'm_ = class_means(texts, np.arange(len(texts)) % 2, TX["mt"], TX["mr"], LAYERS)',
                'MU[key] = {l: v.mean(0, keepdim=True).expand(2, 3, D).contiguous() for l, v in m_.items()}']
        check("text pick, chat wrapping and fold averaging as Run 20's", all(x in src20 and x in src21 for x in pick))
        check("means layers as Run 20's (16-59)", sorted({l for v in R21.BANDS.values() for l in v}) == list(range(16, 60)))
    else:
        print("NOTE run20_chatmu.py not found; verbatim checks skipped")
    # ---------------------------------------------------------------- run modules: only existing attributes
    tree = ast.parse((HERE / "run21_chain.py").read_text())

    def names_of(path):
        t = ast.parse(Path(path).read_text())
        out = {n.name for n in ast.walk(t) if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
        out |= {x.id for n in ast.walk(t) if isinstance(n, ast.Assign) for x in n.targets if isinstance(x, ast.Name)}
        out |= {e.id for n in ast.walk(t) if isinstance(n, ast.Assign) for x in n.targets if isinstance(x, ast.Tuple) for e in x.elts if isinstance(e, ast.Name)}
        return out

    for mod, fn in (("R2", "lesion_formats.py"), ("R4", "lesion_answers.py"), ("R5", "lesion_anomia.py"), ("R9C", "run9c_lesion.py"), ("LLOP", "run19_ll_operator.py")):
        used = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id == mod}
        assigned = [n for n in ast.walk(tree) if isinstance(n, (ast.Assign, ast.AugAssign)) and any(
            isinstance(t, ast.Attribute) and isinstance(t.value, ast.Name) and t.value.id == mod for t in (n.targets if isinstance(n, ast.Assign) else [n.target]))]
        check(f"{mod} never assigned", not assigned)
        missing = sorted(used - names_of(HERE / fn))
        check(f"{mod} attributes exist {missing}", not missing)
    import hashlib

    check("LL operator unchanged (sha256 101863a1)", hashlib.sha256((HERE / "run19_ll_operator.py").read_bytes()).hexdigest().startswith("101863a1"))


def main() -> None:
    tiny = _opt("--tiny", "/tmp/r20_tiny")
    out = Path(_opt("--out", "/tmp/r21_cpu"))
    sys.path[:0] = [str(HERE), str(SRC)]
    sys.modules["modal"] = None  # the harness's Modal block is skipped
    import torch

    import jsp.lm as JL
    import run21_chain as R21

    sys.modules.pop("modal", None)
    static_checks(R21, tiny)
    if "--static" in sys.argv:
        print(f"{len(fails)} failures", flush=True)
        sys.exit(1 if fails else 0)
    if not (Path(tiny) / "model.safetensors").exists():
        build_tiny(tiny)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    R2, R4, R5, R9C, LLOP = R21._mods()
    # ---------------------------------------------------------------- patches: paths, small band, CPU model, fake lens
    R21.PATHS.update({"items": str(WS / R21.ITEMS_REL), "pool": str(WS / R21.POOL_REL), "results": str(out / "vol")})
    R21.BANDS.clear()
    R21.BANDS.update({"29-59": [29, 31, 33], "24-49": [24, 29], "16-49": [16, 24, 29]})
    R21.LAYERS[:] = [16, 24, 29, 31, 33]
    R2.MODELS["qwen27"] = dict(R2.MODELS["qwen27"], model_id=tiny, band=[29, 31, 33])
    orig_lm = JL.LM

    def cpu_lm(model_id, *a, **k):
        return orig_lm(model_id, device="cpu", dtype=torch.float32)

    JL.LM = cpu_lm
    D = 64
    g = torch.Generator().manual_seed(1)
    jac = {l: (torch.eye(D) + 0.5 * torch.randn(D, D, generator=g) / D**0.5).float() for l in range(63)}
    R2._load_lens = lambda *a, **k: (types.SimpleNamespace(jacobians=jac, source_layers=sorted(jac)), "fake-lens")
    # a fake Run 20 means artifact ([2, 3, D] per layer) for run 1, [3, D] under "chat" for run 2
    art1 = out / "chat_mu_a.pt"
    torch.save({l: torch.randn(2, 3, D, generator=g) for l in R21.LAYERS}, art1)
    art2 = out / "chat_mu_b.pt"
    torch.save({"chat": {str(l): torch.randn(3, D, generator=g) for l in R21.LAYERS}}, art2)
    names = [a["name"] for a in R21.ARMS]
    cfg = {"tag": "", "t_max": 1e9, "t_hard": 1e9, "text_smoke_n": 9, "smoke_stories": 3, "ll_k": 5, "ll_source": "test", "chat_mu_path": str(art1),
           "flip_arms": ["dis|29-59|kd4|chat"], "load_kill": 600}
    quick = "--quick" in sys.argv  # shorter generation (8 tokens) and runs 1, 3b and 4 only
    if quick:
        cfg["max_new"] = 8
    t0 = time.time()
    res = R21._run21("qwen27", "smoke", cfg, _Vol(), _Vol())
    print(f"run 1 {time.time() - t0:.0f}s", flush=True)
    check("every arm ran", res["arms"] == names and not res["skipped"], f"{res['arms']} skipped {res['skipped']}")
    check("no arm errors", not res.get("errors"), json.dumps(res.get("errors"))[:1500])
    check("result saved on the volume path", (out / "vol" / "lw600" / "run21" / "qwen27" / "smoke" / "results.json").exists())
    n_it = len(res["items"]["ids"])
    check("3 stories x 3 depths", n_it == 9 and sorted(res["items"]["depth"]) == [1, 1, 1, 2, 2, 2, 3, 3, 3], str(res["items"]["depth"]))
    SE = res["sets"]
    for n in names:
        okb = all(n in SE[sn]["conds"] for sn in R21.SETS)
        check(f"readouts {n}", okb)
        if not okb:
            continue
        ab, fr = SE["ab"]["conds"][n], SE["free"]["conds"][n]
        check(f"ab both orders {n}", len(ab) == 2 * n_it and all({"z", "mass", "top"} <= set(o) for o in ab.values()))
        check(f"free rows and fields {n}", len(fr) == n_it and all({"top", "top_gold", "rank", "lodds", "p_nl", "p_think", "text_raw", "n_new", "stop",
                                                                     "lenient", "exact", "anywhere", "foil", "zipf"} <= set(o) for o in fr.values()))
        check(f"free lengths {n}", all(1 <= o["n_new"] <= cfg.get("max_new", R21.STATE_MAX) and o["stop"] in ("eos", "done", "max") for o in fr.values()),
              str([(o["n_new"], o["stop"]) for o in fr.values()][:5]))
        if n != "clean":
            check(f"removed norm {n}", all(v is not None and v > 0 for v in res["removed"][n].values()), str(res["removed"].get(n)))
    check("clean has no removed norm", all(v is None for v in res["removed"].get("clean", {}).values()))
    check("LL k from cfg", res["ll"].get("k") == 5 and res["arm_specs"]["ll|29-59|chat"]["k"] == 5, json.dumps(res["ll"]))
    m = res["means"]
    check("chat means from the artifact", m["artifact"]["status"] == "ok" and m["source"]["chat"].startswith("Run 20 artifact")
          and m["artifact"]["rel_diff_vs_in_container"] is not None, json.dumps(m["artifact"])[:300])
    t = res["text"].get("dis|29-59|kd4|chat", {})
    check("flips: flip_arms, the 24-49 J target and the matched random arm only", set(res["text"]) == {"dis|29-59|kd4|chat", "jin|24-49|k10|chat", "dis|24-49|kdm|chat"}
          and all(0 <= t[f]["flip"] <= 1 for f in ("raw", "chat")), str(sorted(res["text"])))
    km = res["kd_match"]
    check("k_d searched for 24-49 against J 24-49 chat's chat flip", isinstance(km.get("kd"), int) and km.get("target_source") == "measured here" and km.get("grid")
          and res["arm_specs"]["dis|24-49|kdm|chat"]["kd"] == km["kd"] and res["text"]["dis|24-49|kdm|chat"]["kd"] == km["kd"]
          and "chat" in res["text"]["jin|24-49|k10|chat"], json.dumps({k_: v for k_, v in km.items() if k_ != "grid"})[:300])
    print("  k_d grid", {k_: round(v["flip"], 3) for k_, v in km["grid"].items()}, "target sub", km["target_sub_flip"])
    ex = SE["free"]["example"]
    check("free prompt: chat template, thinking disabled, instruction", ex.endswith("Answer with one word.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"),
          repr(ex[-120:]))
    exa = SE["ab"]["example"]
    check("A/B prompt", "A) " in exa and "B) " in exa and "Answer with A or B.<|im_end|>" in exa, repr(exa[-160:]))
    print("  clean free outputs", [o["text_raw"][:30] for o in list(SE["free"]["conds"]["clean"].values())[:3]])
    print("  J chat free outputs", [o["text_raw"][:30] for o in list(SE["free"]["conds"]["jin|29-59|k10|chat"].values())[:3]])
    (out / "res" / "run21_parts").mkdir(parents=True, exist_ok=True)
    (out / "res" / "run21_parts" / "qwen27_smoke.json").write_text(json.dumps(res))
    # ---------------------------------------------------------------- run 2: LL k searched here, [3, D] artifact under "chat"
    if quick:
        cfg3b = dict(cfg, tag="_kdm", arms=["dis|24-49|kdm|chat"], flip_arms=[], kd_m=7, kd_m_source="test")
        res3b = R21._run21("qwen27", "smoke", cfg3b, _Vol(), _Vol())
        check("quick: k_d from cfg, no errors", res3b["kd_match"] == {"band": "24-49", "kd": 7, "source": "test"} and not res3b.get("errors"))
        cfg4 = dict(cfg, tag="_hard", arms=["clean", "dis|29-59|kd4|chat"], flip_arms=[], t_hard=0.0, chat_mu_path="/nonexistent/chat_mu.pt")
        res4 = R21._run21("qwen27", "smoke", cfg4, _Vol(), _Vol())
        check("quick: t_hard skips every readout", len(res4["skipped"]) == 4 and not any(res4["sets"][sn]["conds"] for sn in res4["sets"]))
        an = HERE / "run21_analyze.py"
        r = subprocess.run([sys.executable, str(an), "smoke", "--res", str(out / "res"), "--nb", "200"], capture_output=True, text=True)
        print(r.stdout[-3000:])
        check("quick: run21_analyze.py smoke", r.returncode == 0, r.stderr[-2500:])
        print(f"{len(fails)} failures", flush=True)
        sys.exit(1 if fails else 0)
    cfg2 = dict(cfg, tag="_ll", arms=["clean", "ll|29-59|chat"], flip_arms=[], chat_mu_path=str(art2), ll_evals=3)
    cfg2.pop("ll_k")
    res2 = R21._run21("qwen27", "smoke", cfg2, _Vol(), _Vol())
    check("run 2 no arm errors", not res2.get("errors"), json.dumps(res2.get("errors"))[:1500])
    ll = res2["ll"]
    check("LL k searched against J chat's chat flip", isinstance(ll.get("k"), int) and ll.get("grid") and "jin|29-59|k10|chat" in res2["text"]
          and "chat" in res2["text"]["jin|29-59|k10|chat"], json.dumps(ll)[:300])
    check("artifact [3, D] under chat", res2["means"]["artifact"]["status"] == "ok")
    # ---------------------------------------------------------------- run 3: determinism of J chat
    cfg3 = dict(cfg, tag="_det", arms=["jin|29-59|k10|chat"], flip_arms=[])
    res3 = R21._run21("qwen27", "smoke", cfg3, _Vol(), _Vol())
    a_ = "jin|29-59|k10|chat"
    check("J chat reproduces exactly without the other arms", all(res3["sets"][sn]["conds"][a_] == res["sets"][sn]["conds"][a_] for sn in R21.SETS))
    # ---------------------------------------------------------------- run 3b: k_d given (Run 20's), and a given target flip
    cfg3b = dict(cfg, tag="_kdm", arms=["dis|24-49|kdm|chat"], flip_arms=[], kd_m=7, kd_m_source="test")
    res3b = R21._run21("qwen27", "smoke", cfg3b, _Vol(), _Vol())
    check("run 3b no arm errors", not res3b.get("errors"), json.dumps(res3b.get("errors"))[:1500])
    check("k_d from cfg, no search, no text evals", res3b["kd_match"] == {"band": "24-49", "kd": 7, "source": "test"} and not res3b["text"]
          and res3b["arm_specs"]["dis|24-49|kdm|chat"]["kd"] == 7, json.dumps(res3b["kd_match"]))
    cfg3c = dict(cfg, tag="_kdt", arms=["dis|24-49|kdm|chat"], flip_arms=[], kd_target_sub_flip=0.5, kd_target_flip=0.5, kd_target_source="test", kd_evals=2)
    res3c = R21._run21("qwen27", "smoke", cfg3c, _Vol(), _Vol())
    check("run 3c no arm errors", not res3c.get("errors"), json.dumps(res3c.get("errors"))[:1500])
    check("k_d search with a given target skips the J text eval", res3c["kd_match"].get("target_source") == "test" and "jin|24-49|k10|chat" not in res3c["text"]
          and set(res3c["text"]) == {"dis|24-49|kdm|chat"}, str(sorted(res3c["text"])))
    # ---------------------------------------------------------------- run 4: hard stop; missing artifact falls back
    cfg4 = dict(cfg, tag="_hard", arms=["clean", "dis|29-59|kd4|chat"], flip_arms=[], t_hard=0.0, chat_mu_path="/nonexistent/chat_mu.pt")
    res4 = R21._run21("qwen27", "smoke", cfg4, _Vol(), _Vol())
    check("t_hard skips every readout", len(res4["skipped"]) == 2 * 2 and not any(res4["sets"][sn]["conds"] for sn in res4["sets"]), str(res4["skipped"]))
    check("missing artifact: in-container chat means", res4["means"]["source"]["chat"].startswith("in-container") and "not found" in res4["means"]["artifact"]["status"])
    # ---------------------------------------------------------------- analysis on run 1
    an = HERE / "run21_analyze.py"
    if an.exists():
        r = subprocess.run([sys.executable, str(an), "smoke", "--res", str(out / "res"), "--nb", "200"], capture_output=True, text=True)
        print(r.stdout[-7000:])
        check("run21_analyze.py smoke", r.returncode == 0, r.stderr[-2500:])
        for f in ("run21_smoke_summary.txt", "run21_smoke_summary.json"):
            check(f"analysis wrote {f}", (out / "res" / f).exists())
    else:
        check("run21_analyze.py exists", False)
    print(f"{len(fails)} failures", flush=True)
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
