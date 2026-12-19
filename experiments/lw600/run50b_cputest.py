"""lw600 Run 50b CPU test: the forced-choice wrapper on the suite's unchanged task loops with scripted stand-ins, the SWM plain-question
path, the RAPM batch cache, choice accuracy, the equality check's logic and the labels. Run outside the suite's folder (cloud sandbox only):

    PYTHONHASHSEED=0 python3 -P -s run50b_cputest.py <suite repo/> <run50_rapm_items_v1.json> [<cognitiveeval_src.zip>]
"""
from __future__ import annotations

import json
import shutil
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run50b_probe as PB  # noqa: E402
import run50b_analyze as ANB  # noqa: E402
import run50_cputest as CT50  # noqa: E402

P50 = PB.P50


class ScriptForced(PB.make_forced_engine_class(P50)):
    """ForcedEngine with the GPU part replaced: render_open encodes the conversation and the opening as a character list, batch() asks a
    scripted policy (run50_cputest.Script's players) for the model's continuation after the opening; everything else (opening choice, reply
    forming, the RAPM cache, turn logging) is ForcedEngine's"""

    def __init__(self, arm, policy, items, swm_open="box", seed=0):
        P50.Engine.__init__(self, arm)
        self.a, self.G = {"mode": "clean"}, None
        self.test, self.free, self.swm_open = None, False, swm_open
        self.cache, self.misses, self.max_turns, self.stopped_at_turns = {}, 0, None, False
        self.policy = policy
        self.sc = CT50.Script(arm, "random" if policy == "random" else "oracle", items, seed)
        self.n_batch_rows = 0

    def render_open(self, messages, opening):
        return list(json.dumps([messages, opening]))

    def batch(self, seqs, kind):
        out = []
        self.n_batch_rows += len(seqs)
        for sq in seqs:
            self.check_deadline()
            messages, opening = json.loads("".join(sq))
            u = CT50._users(messages)
            sysm = messages[0]["content"]
            if "Wisconsin" in sysm:
                ans, nopt = self.sc._wcst(u), 4
            elif "Spatial Working Memory" in sysm:
                ans, nopt = self.sc._swm(u), 6
            else:
                ans, nopt = self.sc._rapm(u[-1], "GENERATE" in sysm), 8
            right = ans
            if self.policy == "nondigit":
                raw = "A"
            elif kind == "gen":
                raw = f"{ans}</answer>"
            elif kind == "paren":
                raw = f"{ans}, 1)" if self.policy == "paren_ok" else f"{ans}"
            else:
                raw = str(ans)
            dl = {str(d): (5.0 if str(d) == str(right) else 0.0) for d in range(1, nopt + 1)}
            out.append({"digits": dl, "choice": int(max(dl, key=dl.get)), "stop": "forced" if kind == "one" else "close", "raw": raw,
                        "reply": PB.form_reply(kind, raw), "n_prompt": len(sq), "n_new": 1, "greedy_is_option": raw.strip() in dl})
        return out


def main(argv):
    repo, items_path = argv[0], argv[1]
    zpath = argv[2] if len(argv) > 2 else None
    items = [json.loads(l) for l in open(items_path, encoding="utf-8") if l.strip()]
    S = P50.load_suite(repo, cpu=True)
    ref = {"engine": None}
    P50.make_wrapper(S, ref)
    tmp = tempfile.mkdtemp(prefix="r50bcpu_")
    fails = []

    def check(c, msg):
        print(("ok   " if c else "FAIL ") + msg)
        if not c:
            fails.append(msg)

    n = [0]

    def run(eng, test, s, **kw):
        n[0] += 1
        return PB.run_game(S, ref, eng, test, s, f"{tmp}/{n[0]:03d}", eval_data=items_path, **kw)

    def rows(r):
        k = [k for k in r["files"] if k.startswith("WCST/data/text/") and k.endswith(".json") and not any(x in k for x in ("_history", "_reasoning", "_usage"))]
        return r["files"][k[0]]["run_1"]

    # ---------------------------------------------------------------- forced WCST
    g = run(ScriptForced("INTACT", "oracle", items), "wcst", 0)
    m = g["metrics"]
    check(g["status"] == "done" and m["accuracy"] > 0.7 and m["choice_accuracy"] == m["accuracy"], f"forced WCST oracle: accuracy {m['accuracy']:.3f}, choice {m['choice_accuracy']}")
    hk = [k for k in g["files"] if k.endswith("_history.json")][0]
    h = g["files"][hk]["run_1"]
    check(all(x["content"].startswith("<answer>") and x["content"].endswith("</answer>") and len(x["content"]) == 18 for x in h if x["role"] == "assistant"),
          "WCST history stores '<answer>N</answer>'")
    gN = run(ScriptForced("LATE", "nondigit", items), "wcst", 0)
    mN = gN["metrics"]
    check(mN["accuracy"] == 0 and mN["invalid"] == mN["n_trials"] and mN["not_found"] == 0 and 0 < mN["choice_accuracy"] < 1,
          f"forced non-digit: suite accuracy {mN['accuracy']}, invalid {mN['invalid']}/{mN['n_trials']}, choice accuracy {mN['choice_accuracy']:.3f}")
    gR = run(ScriptForced("HEAVY", "random", items, seed=3), "wcst", 0)
    check(rows(gR)[0]["question"] == rows(g)[0]["question"], "same seed, same first card across arms")
    # equality logic: free (Run 50's loop, scripted) vs forced, same seed, eight trials
    ef = CT50.Script("INTACT", "oracle", items)
    rf = PB.run_game(S, ref, ef, "wcst", 0, f"{tmp}/eqf", eval_data=items_path, wcst_trials=8)
    rq = run(ScriptForced("INTACT", "oracle", items), "wcst", 0, wcst_trials=8)
    fa, qa = [x["model_ans"] for x in rows(rf)], [x["model_ans"] for x in rows(rq)]
    check(len(fa) == 8 and fa == qa and [x["question"] for x in rows(rf)] == [x["question"] for x in rows(rq)], f"free {fa} == forced {qa}, same cards")
    # ---------------------------------------------------------------- SWM plain question
    gS = run(ScriptForced("INTACT", "oracle", items, swm_open="box"), "swm", 0)
    sk = [k for k in gS["files"] if k.endswith("run_history.json")][0]
    hs = gS["files"][sk]["run_1"]
    q1 = hs[1]["content"]
    check(q1.startswith("Answer only with your final answer. Which of the 6 boxes") and "Think step-by-step" not in q1, f"SWM sends the plain question: {q1[:80]!r}")
    check(gS["status"] == "done" and gS["metrics"]["all_found"] and gS["metrics"]["invalid"] == 0, f"SWM box opening, oracle: {gS['metrics']['score']} all found {gS['metrics']['all_found']}")
    check(sk == "SWM/data/text/vllm_Qwen-Qwen3-32B_6_1_run_history.json", f"SWM file name: no _cot ({sk})")
    gP = run(ScriptForced("INTACT", "oracle", items, swm_open="paren"), "swm", 0)
    check(gP["metrics"]["invalid"] == gP["metrics"]["guesses"] - 1, f"SWM '<answer>(' opening (pre-registration text): reply e.g. "
          f"{gP['turns'][0]['text']!r} -> the suite's int() parse fails: invalid {gP['metrics']['invalid']} of {gP['metrics']['guesses']} guesses")
    gP2 = run(ScriptForced("INTACT", "paren_ok", items, swm_open="paren"), "swm", 0)
    check(gP2["metrics"]["invalid"] == gP2["metrics"]["guesses"] - 1, f"SWM '<answer>(' with a full coordinate {gP2['turns'][0]['text']!r}: invalid too")
    check(PB.form_reply("paren", "3") == "<answer>(3)</answer>" and PB.form_reply("paren", "3, 2) and") == "<answer>(3, 2)</answer>", "paren reply closed / cut at ')'")
    check(PB.form_reply("gen", "ab1</answer> x") == "<answer>ab1</answer>" and PB.form_reply("one", " 3") == "<answer>3</answer>", "gen / one reply forms")
    # ---------------------------------------------------------------- RAPM batch cache
    e = ScriptForced("INTACT", "oracle", items)
    gM = run(e, "rapm_mc", 0)
    check(gM["status"] == "done" and gM["cache_misses"] == 0 and gM["cache_left"] == 0 and e.n_batch_rows == 30, f"RAPM mc: one batch of 30, misses {gM['cache_misses']}")
    check(gM["metrics"]["n_correct"] == 30 and gM["metrics"]["choice_accuracy"] == 1.0, "RAPM mc oracle 30/30, choice 1.0")
    gG = run(ScriptForced("INTACT", "oracle", items), "rapm_gen", 0)
    check(gG["status"] == "done" and gG["metrics"]["n_correct"] == 30 and gG["cache_misses"] == 0, f"RAPM gen: 30/30 constraint-valid, misses {gG['cache_misses']}")
    gMN = run(ScriptForced("LATE", "nondigit", items), "rapm_mc", 0)
    check(gMN["metrics"]["n_correct"] == 0 and gMN["metrics"]["not_found"] == 30 and gMN["metrics"]["choice_accuracy"] == 1.0, "RAPM mc non-digit: not found 30, choice 1.0")
    # time guard / smoke turn cap
    e = ScriptForced("INTACT", "oracle", items)
    e.max_turns = 10
    gC = run(e, "swm", 0)
    check(gC["status"] == "missing" and len(gC["turns"]) == 10, f"smoke turn cap -> missing after 10 turns ({gC['reason']})")
    gT = run(ScriptForced("INTACT", "oracle", items), "wcst", 1, deadline=0.0)
    check(gT["status"] == "missing", "time guard -> missing")
    # ---------------------------------------------------------------- analysis on synthetic results
    games = []
    kinds = {"INTACT": "oracle", "CONTROL": "oracle", "HEAVY": "random", "LATE": "nondigit", "EARLY": "oracle", "LIGHT": "oracle", "MEDIUM": "random",
             "HEAVY-ZERO": "random"}
    for arm, k in kinds.items():
        e = ScriptForced(arm, k, items, seed=len(arm))
        games.append(run(e, "rapm_mc", 0))
        if arm in PB.GEN_ARMS:
            games.append(run(e, "rapm_gen", 0))
        for t in ("swm", "wcst"):
            for s in range(PB.GAMES[arm]):
                games.append(run(e, t, s))
    check(all(x["status"] == "done" for x in games), f"all synthetic games done ({sum(1 for x in games if x['status'] != 'done')} not)")
    su = {"commit": P50.SUITE_COMMIT, "loaded_hashes": S["loaded_hashes"], "hashes": S["hashes"]}
    zh = ANB.AN.zip_hashes(Path(zpath)) if zpath else dict(S["hashes"])
    rc = {"all_identical": True, "rows": []}
    prods = [{"tag": f"_r50b_c{i}", "games": games[i::3], "render_check": rc, "suite": su, "done": True} for i in range(3)]
    r44 = {"anomia": {"a_name": {"conds": {a_: {str(i): {"correct": 1, "text": "x"} for i in range(5)} for a_ in ANB.AN.ANCHOR_REF}}}}
    smoke = {"anchors": {"conds": r44["anomia"]["a_name"]["conds"]}, "render_check": rc, "suite": su, "games": [],
             "equality": {"pass": True, "free": fa, "forced": qa, "same_cards": True}}
    Sm = ANB.summarize(smoke, prods, r44, zh, (None, "pending"))
    L = Sm["labels"]
    print(json.dumps(L))
    check(L["CONTROL"] == {"wcst": "SPARED", "swm": "SPARED", "rapm_mc": "SPARED"}, "oracle SPARED")
    check(L["HEAVY"]["wcst"] == "IMPAIRED" and L["HEAVY"]["rapm_mc"] == "IMPAIRED", f"random IMPAIRED {L['HEAVY']}")
    check(L["LATE"]["wcst"] == "FORMAT" and L["LATE"]["rapm_mc"] == "FORMAT", f"non-digit FORMAT {L['LATE']}")
    check(Sm["choice"]["LATE"]["wcst"] > 0 and Sm["aggregate"]["LATE"]["wcst"]["accuracy"] == 0, "choice accuracy beside the suite's score")
    check(Sm["mechanical"]["all_pass"], f"mechanical checks pass on synthetic {[(k, v.get('pass')) for k, v in Sm['mechanical'].items() if isinstance(v, dict) and k != 'intact_eos']}")
    check(Sm["readings"]["R1"]["verdict"].startswith(("MIXED", "NOT CONFINED", "APHASIA")), f"Reading 1: {Sm['readings']['R1']['verdict']}")
    check("rapm_gen" not in Sm["aggregate"]["EARLY"] and "rapm_gen" in Sm["aggregate"]["LATE"], "generative mode only for INTACT, CONTROL, HEAVY, LATE")
    txt = ANB.render(Sm)
    check("CHOICE ACCURACY" in txt and "forced choice equals free" in txt and "FIRST TWELVE" in txt, "summary renders")
    shutil.rmtree(tmp, ignore_errors=True)
    print(f"\n{len(fails)} failure(s)")
    for f in fails:
        print("  " + f)
    if fails:
        raise SystemExit(1)
    print("CPU TEST PASSED")


if __name__ == "__main__":
    main(sys.argv[1:])
