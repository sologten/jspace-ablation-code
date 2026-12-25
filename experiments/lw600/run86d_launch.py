"""Run 86's addendum 3 (experiments/lw600/run86d_long.py): test | spawn | status | fetch | analyze
  test      local test with run86_cputest.py's toy model: the job runs, every answer goes to its end token or to 16 tokens, and the text up to Run 86's stop is what the
            tested script run86c_partial.py writes
  spawn     one call, only if its worst case fits under the cap of $4.00 with all earlier calls at their real times
  analyze   the readings of LW600_prereg_run86_addendum3.md, written to results/lw600/run86d_summary.txt
"""
import json
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PARTS, CALLS = HERE.parents[1] / "results" / "lw600" / "run86_parts", HERE / "run86d_calls.txt"
CFG = {"tag": "", "t_max": 150, "load_kill": 100, "hard_stop": 200}
USD_PER_MIN, CAP = 0.095, 4.00


def test():
    import contextlib
    import importlib.util
    import io
    import shutil

    import run86_cputest as T
    import run86c_cputest as C

    T.build_tiny()
    A, _, _, _ = C.setup()
    B = C.load("run86d_long", T.TMP / "code_d")
    A.JOBS["gemmaC"]["sets"], A.STORY_MAX, B.LONG_MAX = {"stories": ("mean",)}, 6, 6
    B.PATHS = A.PATHS
    items = json.load(open(A.PATHS["stories"]))["items"]
    (T.TMP / "two.json").write_text(json.dumps({"items": [x for x in items if x["depth"] in (1, 3)]}))
    a, b = T.run(A, "gemmaC")[0]["sets"]["stories"], T.run(B, "gemmaD")[0]["sets"]
    A_ = {r["id"]: a["arms"]["mean"][str(i)] for i, r in enumerate(a["rows"])}
    B_ = {r["id"]: s["arms"]["mean"][str(i)] for s in b.values() for i, r in enumerate(s["rows"])}
    T.check("same questions, each set with its own number of steps", set(A_) == set(B_) and all(r["steps"] == int(n[-1]) for n, s in b.items() for r in s["rows"]), str(sorted(B_)))
    for i in B_:
        x, y = A_[i], B_[i]
        T.check(f"answer {i}: goes to the end or to {B.LONG_MAX} tokens, and begins as the tested script's", (y["stop"] == "end" or y["n_new"] == B.LONG_MAX) and y["text"].startswith(x["text"]) and y["lp_right"] == x["lp_right"], f"{x['n_new']} then {y['n_new']} tokens")
    print("ALL PASS" if not T.fails else f"FAILED {T.fails}")
    shutil.rmtree(T.TMP, ignore_errors=True)
    del contextlib, importlib, io


def used():
    return sum(json.loads((PARTS / f"{j}_run.json").read_text())["wall_s"] / 60 * USD_PER_MIN + 0.05 for j in ("qwen", "gemmaA", "gemmaB", "qwenB", "gemmaC", "qwenC"))


def spawn():
    import modal

    worst = (CFG["hard_stop"] + 60) / 60 * USD_PER_MIN
    print(f"about ${used():.2f} used, worst case of this call ${worst:.2f}, cap ${CAP:.2f}")
    if CALLS.exists() or used() + worst > CAP:
        raise SystemExit("not spawned")
    call = modal.Function.from_name("lw600-r86d", "run86d").spawn("gemmaD", "run", json.dumps(CFG))
    CALLS.write_text(f"spawned {call.object_id} gemmaD_run app=lw600-r86d {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}\n")
    print(CALLS.read_text())


def status(fetch=False):
    import run86_launch as L

    fid, name = CALLS.read_text().split()[1:3]
    st, res = L.state(fid)
    print(f"{fid} {name}: {st}" + (f"; {L.brief(res)}" if res else ""))
    if fetch and res and not (PARTS / f"{name}.json").exists():
        (PARTS / f"{name}.json").write_text(json.dumps(res))
        print("  saved")


def analyze():
    import run86_word_problems as W

    P21 = W._imp("run21_chain")
    d, old = json.loads((PARTS / "gemmaD_run.json").read_text()), json.loads((PARTS / "gemmaA_run.json").read_text())
    items = {x["id"]: x for x in json.loads((HERE / "data" / "run21_items_v1.json").read_text())["items"]}
    O = old["sets"]["stories"]
    rows = [(r, s["arms"]["mean"][str(i)]) for s in d["sets"].values() for i, r in enumerate(s["rows"])]
    first = {r["id"]: O["arms"]["mean"][str(i)]["text"] for i, r in enumerate(O["rows"])}
    out = [f"errors {list(d['errors'])}, skipped {d['skipped']}, edit check {d['edit_check']['ok']}, {d['wall_s'] / 60:.1f} min"]

    def has(text, word):
        return bool(re.search(r"(?<![^\W\d_])" + re.escape(word) + r"(?![^\W\d_])", text, re.I))

    n_same, tot, ex = 0, {}, []
    for r, x in rows:
        it = items[r["id"]]
        n_same += P21.parse_answer(x["text"])["first"] == P21.parse_answer(first[r["id"]])["first"]
        right, other = any(has(x["text"], w) for w in [it["answer"]] + list(it["accept"])), has(x["text"], it["foil"])
        t = tot.setdefault(r["steps"], {"n": 0, "right word somewhere, other answer nowhere": 0, "right word somewhere": 0, "other answer somewhere": 0, "first word right": 0, "ended by itself": 0})
        for k, v in (("n", 1), ("right word somewhere, other answer nowhere", right and not other), ("right word somewhere", right), ("other answer somewhere", other),
                     ("first word right", P21.score_free(x["text"], it)["lenient"]), ("ended by itself", x["stop"] == "end")):
            t[k] += int(v)
        ex.append(f"  {r['steps']} step(s)  {it['answer']:<10s} other {it['foil']:<10s} {'RIGHT' if right and not other else 'both' if right else 'other' if other else '':5s} {x['text']!r}")
    out.append(f"check: first word as in Run 86 in {n_same} of {len(rows)} (needs 110)")
    for k, t in tot.items():
        v = t["right word somewhere, other answer nowhere"]
        out.append(f"{k} step(s): {t} -> " + ("can write it, not cleanly" if v >= 30 else "can't write it stands" if v < 15 else "between: give both numbers"))
    (HERE.parents[1] / "results" / "lw600" / "run86d_summary.txt").write_text("\n".join(out + ["", "EVERY ANSWER"] + ex) + "\n")
    print("\n".join(out + [""] + ex))


c = sys.argv[1] if len(sys.argv) > 1 else "status"
{"test": test, "spawn": spawn, "status": status, "fetch": lambda: status(True), "analyze": analyze}[c]()
