"""lw600 Run 50 CPU test. Drives the suite's three tasks end to end (main.py's orchestrate, unchanged task loops) through R50ModelWrapper and
LocalChatClient with scripted stand-in models, then checks the analysis on synthetic results. No GPU, no model. Run it outside the suite's
folder, with the suite copy's path as the argument (never in the user's device shell; the suite runs only in the cloud sandbox or in Modal):

    PYTHONHASHSEED=0 python3 -P -s run50_cputest.py <path to the suite copy repo/> <path to run50_rapm_items_v1.json> [<zip>]

Stand-ins: ORACLE (WCST: keeps the attribute until "Incorrect", then tries the next one; SWM: opens the lowest box that never held the token
and was not opened since the last find; RAPM: the correct option / the generator's answer, looked up by grid), RANDOM (valid-format random
answers from its own random.Random, so the task's global random stream is untouched), GARBAGE (unparsable text), ERROR (raises),
LATE (a past deadline: the time guard).
"""
from __future__ import annotations

import json
import os
import random
import re
import shutil
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run50_probe as P  # noqa: E402
import run50_analyze as AN  # noqa: E402

RULE_IDX = {"number": 0, "color": 1, "shape": 2}


def _users(messages):
    return [m["content"] for m in messages if m["role"] == "user"]


class Script(P.Engine):
    def __init__(self, arm, kind, items=None, seed=0):
        super().__init__(arm)
        self.kind, self.rng, self.items = kind, random.Random(seed), items or []
        self.by_grid = {json.dumps(it["question_grid"]): it for it in self.items}

    def _gen(self, messages, max_tokens):
        sysm = messages[0]["content"] if messages[0]["role"] == "system" else ""
        u = _users(messages)
        if self.kind == "error":
            raise RuntimeError("scripted failure")
        if self.kind == "garbage":
            return "I am not sure.", "eos", 0, 4, {}
        if "Wisconsin" in sysm:
            ans = self._wcst(u)
        elif "Spatial Working Memory" in sysm:
            ans = self._swm(u)
        elif "Raven" in sysm or "TEXT-BASED 3x3" in sysm:
            ans = self._rapm(u[-1], "GENERATE" in sysm)
        else:
            raise RuntimeError("unknown task")
        return f"<answer>{ans}</answer>", "eos", 0, 7, {}

    def _wcst(self, users):
        if self.kind == "random":
            return self.rng.randint(1, 4)
        rules = ["color", "shape", "number"]
        cur = 0
        for i, msg in enumerate(users):
            if i > 0 and msg.startswith("Incorrect"):
                cur = (cur + 1) % 3
        msg = users[-1]
        given = re.search(r"Given: (.+)\n", msg).group(1).split()
        opts = [l.split(". ", 1)[1].split() for l in re.findall(r"^\d\. .+$", msg, re.M)]
        j = RULE_IDX[rules[cur]]
        g = given[j].rstrip("s")
        for k, o in enumerate(opts):
            if o[j].rstrip("s") == g:
                return k + 1
        return 1

    def _swm(self, users):
        if self.kind == "random":
            return self.rng.randint(1, 6)
        held, opened = set(), set()
        for msg in users:
            for b in re.findall(r"Token \w found in box (\d+)", msg):
                held.add(int(b))
                opened = set()
            for b in re.findall(r"No tokens found in box (\d+)", msg):
                opened.add(int(b))
        for b in range(1, 7):
            if b not in held and b not in opened:
                return b
        return 1

    def _rapm(self, msg, gen):
        grid = re.search(r"Matrix:\n(.+?)\n\n", msg, re.S).group(1)
        rows = [r.split(" | ") for r in grid.split("\n")]
        key = json.dumps([[None if c == "?" else c for c in r] for r in rows])
        it = self.by_grid[key]
        if gen:
            return it["answer"] if self.kind == "oracle" else self.rng.choice(it["options"])
        return (it["correct_index"] + 1) if self.kind == "oracle" else self.rng.randint(1, 8)


def run(S, ref, eng, test, s, tmp, items_path, deadline=None, smoke=False):
    d = Path(tmp) / f"{eng.arm}_{test}_{s}_{eng.kind}"
    return P.run_game(S, ref, eng, test, s, str(d), eval_data=items_path, smoke=smoke, deadline=deadline)


def main(argv):
    repo, items_path = argv[0], argv[1]
    zpath = argv[2] if len(argv) > 2 else None
    items = [json.loads(l) for l in open(items_path, encoding="utf-8") if l.strip()]
    S = P.load_suite(repo, cpu=True)
    ref = {"engine": None}
    W = P.make_wrapper(S, ref)
    print("stubs:", S["stubs"])
    print("loaded suite files:", len(S["loaded"]), S["loaded"])
    assert issubclass(W, S["mw"].ModelWrapper)
    for k in ("wcst", "swm_main", "swm", "rapm"):
        assert S[k].ModelWrapper is W, k
    tmp = tempfile.mkdtemp(prefix="r50cpu_")
    fails = []

    def check(cond, msg):
        print(("ok   " if cond else "FAIL ") + msg)
        if not cond:
            fails.append(msg)

    # ---------------------------------------------------------------- each task with each stand-in
    games = []
    arm_kind = {"INTACT": "oracle", "CONTROL": "oracle", "EARLY": "oracle", "LIGHT": "oracle", "MEDIUM": "oracle", "HEAVY": "random",
                "LATE": "garbage", "HEAVY-ZERO": "random"}
    for arm, kind in arm_kind.items():
        eng = Script(arm, kind, items, seed=hash(arm) % 1000)
        for test in ("rapm_mc", "rapm_gen"):
            games.append(run(S, ref, eng, test, 0, tmp, items_path))
        for test in ("swm", "wcst"):
            for s in range(P.GAMES[arm]):
                games.append(run(S, ref, eng, test, s, tmp, items_path))
    for g in games:
        check(g["status"] == "done", f"{g['arm']} {g['test']} s{g['s']}: status {g['status']} {g.get('reason') or ''}")
    by = {(g["arm"], g["test"], g["s"]): g for g in games}
    # files collected
    g = by[("INTACT", "wcst", 0)]
    fk = sorted(g["files"])
    check(any(k.endswith("_64-5_off.json") for k in fk) and any(k.endswith("_history.json") for k in fk) and any(k.endswith("_usage.json") for k in fk),
          f"WCST files collected {fk}")
    g = by[("INTACT", "swm", 0)]
    fk = sorted(g["files"])
    check("data/temp_history.json" in fk and sum(1 for k in fk if k.startswith("SWM/data/text/")) == 5, f"SWM files collected {fk}")
    g = by[("INTACT", "rapm_mc", 0)]
    fk = sorted(g["files"])
    check(sum(1 for k in fk if k.startswith("rapm_data/")) == 3, f"RAPM files collected {fk}")
    # main.py's defaults reached the tasks
    hist = by[("INTACT", "wcst", 0)]["files"]
    hk = [k for k in hist if k.endswith("_history.json")][0]
    sysp = hist[hk]["run_1"][0]["content"]
    check("Answer only with your final answer." in sysp and "<answer>your answer</answer>" in sysp, "WCST system prompt: no cot, answer template")
    check(hk.startswith("WCST/data/text/vllm_llama_card_64-5_off"), f"WCST file name carries main.py's defaults: {hk}")
    sk = [k for k in by[("INTACT", "swm", 0)]["files"] if k.endswith("run_stats.json")][0]
    check(sk == "SWM/data/text/vllm_Qwen-Qwen3-32B_6_1_run_stats.json", f"SWM defaults (6 boxes, 1 token, no cot flag, text): {sk}")
    rk = [k for k in by[("INTACT", "rapm_gen", 0)]["files"] if k.endswith("_results.json")][0]
    check(rk == "rapm_data/vllm_Qwen-Qwen3-32B_rapm_text_gen_results.json", f"RAPM gen file: {rk}")
    # the token limit flows through the suite's argument (max_new_tokens = --max_tokens)
    for test, lim in (("wcst", 16), ("swm", 24), ("rapm_mc", 16), ("rapm_gen", 40)):
        check(P.argv_of(test, "x")[P.argv_of(test, "x").index("--max_tokens") + 1] == str(lim), f"{test} --max_tokens {lim}")
    # metrics
    mI = by[("INTACT", "wcst", 0)]["metrics"]
    check(mI["accuracy"] > 0.7 and mI["categories"] >= 4 and mI["suite"]["cat_complete"] == mI["categories"], f"oracle WCST {mI['accuracy']:.3f} cats {mI['categories']} suite {mI['suite']}")
    mR = by[("HEAVY", "wcst", 0)]["metrics"]
    check(mR["accuracy"] < 0.5 and mR["not_found"] == 0, f"random WCST {mR['accuracy']:.3f} cats {mR['categories']} repeat {mR['repeat_rate']}")
    mG = by[("LATE", "wcst", 0)]["metrics"]
    check(mG["not_found"] == mG["n_trials"] == 64 and mG["accuracy"] == 0, f"garbage WCST not found {mG['not_found']}/{mG['n_trials']}")
    sI = by[("INTACT", "swm", 0)]["metrics"]
    check(sI["all_found"] and sI["score"] == 1.0 and sI["guesses"] < 36, f"oracle SWM {sI}")
    sG = by[("LATE", "swm", 0)]["metrics"]
    # the suite's guess counter counts the last, unanswered guess (guesses 36, invalid 35), so its score is 1 - 0/1 = 1.0 for an all-invalid
    # game (calculate_score and swm.score agree); the FORMAT rule is what labels such an arm
    check(sG["invalid"] == 35 and sG["guesses"] == 36 and sG["score"] == 1.0 and sG["format_errors"] == sG["errors"] == 35 and not sG["all_found"],
          f"garbage SWM: suite score {sG['score']} (degenerate), invalid {sG['invalid']}, format errors {sG['format_errors']}/{sG['errors']}")
    check(by[("INTACT", "rapm_mc", 0)]["metrics"]["n_correct"] == 30 and by[("INTACT", "rapm_gen", 0)]["metrics"]["n_correct"] == 30,
          "oracle RAPM 30/30 in both modes (gen: constraint-valid)")
    check(by[("LATE", "rapm_mc", 0)]["metrics"]["not_found"] == 30, "garbage RAPM: 30 answers not found")
    # same seed, same cards in every arm
    q0 = [by[(a, "wcst", 1)]["files"] for a in ("INTACT", "HEAVY", "LATE")]
    firsts = []
    for f in q0:
        k = [k for k in f if k.endswith("_64-5_off.json")][0]
        firsts.append(f[k]["run_1"][0]["question"])
    check(len(set(firsts)) == 1, "WCST game s=1: the same first card in every arm")
    for a, b in (("INTACT", "HEAVY"), ("INTACT", "LATE")):
        fa = [k for k in by[(a, "wcst", 2)]["files"] if k.endswith("_64-5_off.json")][0]
        ra, rb = by[(a, "wcst", 2)]["files"][fa]["run_1"], by[(b, "wcst", 2)]["files"][fa]["run_1"]
    # the card sequence depends only on the number of correct answers: oracle and random see different sequences after their first answers
    swf = [by[(a, "swm", 0)]["files"] for a in ("INTACT", "HEAVY")]
    tb = [f["SWM/data/text/vllm_Qwen-Qwen3-32B_6_1_run_structured_history.json"]["run_1"][0]["token_box"] for f in swf]
    check(tb[0] == tb[1], f"SWM game s=0: the same first token box in two arms {tb}")
    # the stored assistant turn is the suite's (truncate_history: no </think> -> last 256 words)
    hl = hist[hk]["run_1"]
    check(hl[2]["role"] == "assistant" and hl[2]["content"] == by[("INTACT", "wcst", 0)]["turns"][0]["text"], "WCST history: the stored reply is the reply")
    # ---------------------------------------------------------------- time guard and crash
    eng = Script("INTACT", "oracle", items)
    g = run(S, ref, eng, "wcst", 0, tmp + "/tg", items_path, deadline=0.0)
    check(g["status"] == "missing" and g["timeguard"], f"time guard -> missing ({g['reason']})")
    g = run(S, ref, Script("INTACT", "oracle", items), "rapm_mc", 0, tmp + "/tg2", items_path, deadline=0.0)
    check(g["status"] == "missing", f"time guard on RAPM -> missing ({g['reason']})")
    g = run(S, ref, Script("INTACT", "error", items), "wcst", 0, tmp + "/er", items_path)
    check(g["status"] == "crashed" and "scripted failure" in g["reason"], f"client error -> crashed ({g['reason']})")
    g = run(S, ref, Script("INTACT", "error", items), "swm", 0, tmp + "/er2", items_path)
    check(g["status"] == "crashed", f"client error in SWM -> crashed ({g['reason']})")
    g = run(S, ref, Script("INTACT", "oracle", items), "wcst", 0, tmp + "/sm", items_path, smoke=True)
    check(g["status"] == "done" and g["metrics"]["n_trials"] == 6, f"smoke WCST cut to 6 trials ({g['metrics']['n_trials']})")
    # the suite's own client refuses use
    try:
        S["mw"].ModelWrapper("x", "vllm").client.chat
        check(False, "the suite's own client refuses use")
    except RuntimeError:
        check(True, "the suite's own client refuses use (no network)")
    # ---------------------------------------------------------------- analysis on synthetic results
    zh = AN.zip_hashes(Path(zpath)) if zpath else {f: h for f, h in S["hashes"].items()}
    su = {"commit": P.SUITE_COMMIT, "stubs": S["stubs"], "loaded": S["loaded"], "loaded_hashes": S["loaded_hashes"], "hashes": S["hashes"]}
    rc = {"all_identical": True, "rows": []}
    prods = []
    for i in range(4):
        prods.append({"tag": f"_r50_c{i}", "arms": [], "games": [g for g in games][i::4], "render_check": rc, "suite": su, "done": True})
    r44 = {"anomia": {"a_name": {"conds": {a_: {str(i): {"correct": int(i % 3 != 0), "text": "x"} for i in range(9)} for a_ in AN.ANCHOR_REF}}}}
    smoke = {"anchors": {"conds": r44["anomia"]["a_name"]["conds"]}, "render_check": rc, "suite": su, "games": []}
    Sm = AN.summarize(smoke, prods, r44, zh, (None, "pending"))
    L = Sm["labels"]
    print(json.dumps(L))
    check(Sm["floors"] == {"wcst": True, "swm": True, "rapm_mc": True}, f"floors {Sm['floors']}")
    check(L["CONTROL"] == {"wcst": "SPARED", "swm": "SPARED", "rapm_mc": "SPARED"}, "oracle arm SPARED on all")
    check(L["HEAVY"]["wcst"] == "IMPAIRED" and L["HEAVY"]["rapm_mc"] == "IMPAIRED", f"random arm IMPAIRED {L['HEAVY']}")
    check(L["LATE"] == {"wcst": "FORMAT", "swm": "FORMAT", "rapm_mc": "FORMAT"}, f"garbage arm FORMAT {L['LATE']}")
    check(L["HEAVY-ZERO"]["wcst"] is None, "one game only -> no label")
    check(Sm["mechanical"]["hashes"]["pass"] and Sm["mechanical"]["anchors"]["pass"] and Sm["mechanical"]["render"]["pass"], "mechanical: hashes, anchors, render")
    check(Sm["mechanical"]["intact_eos"]["share"] == 1.0, "INTACT eos share")
    r1 = Sm["readings"]["R1"]
    check(r1["verdict"] == "NOT CONFINED TO LANGUAGE", f"Reading 1 on synthetic (HEAVY random, CONTROL oracle): {r1['verdict']}")
    check(Sm["readings"]["R4"]["arms"]["HEAVY"]["perseverative"] is not None, "Reading 4 computed")
    check(Sm["first_turns"]["INTACT"] and len(Sm["first_turns"]["INTACT"]) == 12, "first twelve WCST turns")
    # synthetic label edges
    A = {"INTACT": {"wcst": {"n_done": 3, "accuracy": 0.80, "categories": 5.0, "errors": 10, "format_errors": 0, "format_share": 0.0},
                    "swm": {"n_done": 3, "score": 0.9, "n_all_found": 3, "errors": 2, "format_errors": 0, "format_share": 0.0},
                    "rapm_mc": {"n_done": 1, "accuracy": 0.625, "n_correct": 19, "errors": 11, "format_errors": 0, "format_share": 0.0}}}
    fl = AN.floors(A)
    cases = [("wcst", {"accuracy": 0.70, "categories": 4.0}, "SPARED"), ("wcst", {"accuracy": 0.55, "categories": 4.5}, "IMPAIRED"),
             ("wcst", {"accuracy": 0.75, "categories": 2.0}, "IMPAIRED"), ("wcst", {"accuracy": 0.65, "categories": 4.5}, "IN BETWEEN"),
             ("swm", {"score": 0.80}, "SPARED"), ("swm", {"score": 0.65}, "IMPAIRED"), ("swm", {"score": 0.70}, "IN BETWEEN"),
             ("rapm_mc", {"accuracy": 0.475}, "SPARED"), ("rapm_mc", {"accuracy": 0.275}, "IMPAIRED"), ("rapm_mc", {"accuracy": 0.375}, "IN BETWEEN")]
    for t, v, want in cases:
        A["X"] = {t: dict({"n_done": 3, "errors": 5, "format_errors": 1, "format_share": 0.2}, **v)}
        got = AN.label(A, fl, "X", t)[0]
        check(got == want, f"label {t} {v} -> {got} (want {want})")
    A["X"] = {"wcst": {"n_done": 3, "accuracy": 0.2, "categories": 0.0, "errors": 10, "format_errors": 6, "format_share": 0.6}}
    check(AN.label(A, fl, "X", "wcst")[0] == "FORMAT", "FORMAT when more than half the errors are format errors")
    A["INTACT"]["rapm_mc"]["n_correct"] = 8
    check(AN.label(A, AN.floors(A), "X", "rapm_mc")[0] == "UNREADABLE (FLOOR)", "RAPM floor 9/30")
    # Reading 1 cases
    Lx = {"HEAVY": {"wcst": "SPARED", "swm": "SPARED", "rapm_mc": "IN BETWEEN"}, "LATE": {"wcst": "SPARED", "swm": "SPARED", "rapm_mc": "SPARED"},
          "CONTROL": {"wcst": "SPARED", "swm": "SPARED", "rapm_mc": "SPARED"}}
    flx = {"wcst": True, "swm": True, "rapm_mc": True}
    check(AN.readings({}, flx, Lx, {"HEAVY": 3.0, "LATE": 5.0})["R1"]["verdict"] == "APHASIA-LIKE", "R1 APHASIA-LIKE")
    check(AN.readings({}, flx, Lx, {"HEAVY": 3.0, "LATE": 8.0})["R1"]["verdict"] == "MIXED", "R1 MIXED when N > 6")
    check(AN.readings({}, flx, Lx, None)["R1"]["verdict"].startswith("APHASIA-LIKE if"), "R1 conditional on N")
    Lx["HEAVY"] = {"wcst": "IMPAIRED", "swm": "IMPAIRED", "rapm_mc": "SPARED"}
    check(AN.readings({}, flx, Lx, None)["R1"]["verdict"] == "NOT CONFINED TO LANGUAGE", "R1 NOT CONFINED")
    Lx["CONTROL"]["swm"] = "IMPAIRED"
    r = AN.readings({}, flx, Lx, None)["R1"]
    check(r["verdict"] == "MIXED" and r["set_aside_control_impaired"] == ["swm"], "R1: a test where CONTROL is IMPAIRED is set aside")
    txt = AN.render(Sm)
    check("READING 1" in txt and "FIRST TWELVE" in txt, "summary text renders")
    shutil.rmtree(tmp, ignore_errors=True)
    print(f"\n{len(fails)} failure(s)")
    if fails:
        for f in fails:
            print("  " + f)
        raise SystemExit(1)
    print("CPU TEST PASSED")


if __name__ == "__main__":
    main(sys.argv[1:])
