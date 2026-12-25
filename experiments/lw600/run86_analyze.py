"""lw600 Run 86 analysis (experiments/lw600/run86_word_problems.py). The rules are those of LW600_prereg_run86.md.

usage: python3 experiments/lw600/run86_analyze.py [--parts DIR] [--out PREFIX]
       defaults: results/lw600/run86_parts, results/lw600/run86_summary (.txt and .json)
Prints the checks first and stops there if check 1 or 2 fails. Every answer is scored again from its saved text. No problem text is needed or printed.
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
WS = HERE.parents[1]
sys.path.insert(0, str(HERE))
_modal = sys.modules.get("modal")
sys.modules["modal"] = None
import run21_chain as R21  # noqa: E402
import run86_word_problems as R86  # noqa: E402

if _modal is None:
    sys.modules.pop("modal")
else:
    sys.modules["modal"] = _modal

RES = WS / "results" / "lw600"
NB, SEED = 10_000, 86
TOL = 2
THEN = {"check_stories": {"intact": 58, "mean": 55, "zero": 57}, "check_sums": {"intact": 40, "mean": 38, "zero": 38}}  # Run 79
FLOOR = {"gsm": 90, "own": 36, "stories": 36, "sums": 34, "easy": 34}
HOLDS, COLLAPSE, SPEC, MORE = 0.85, 0.40, 0.10, 6
NAMES = {"intact": "intact", "mean": "ablated (mean reset)", "zero": "zero reset (paper's)", "random": "random", "zero_not_first": "zero reset, first token spared"}
TITLE = {"gsm": "GSM8K word problems, one number, no steps", "own": "own word problems", "stories": "stories, written", "picks": "stories, picked in both orders",
         "sums": "sums (a + b) x c + d", "easy": "easy sums (a * b) + c"}


def opt(name, default):
    return Path(sys.argv[sys.argv.index(name) + 1]) if name in sys.argv else default


STORY = {x["id"]: x for x in json.load(open(HERE / "data/run21_items_v1.json"))["items"]}
OWN = {x["id"]: x for x in json.load(open(HERE / "data/run86_problems_v1.json"))["items"]}


class Set:
    """one question set of one job: right answers per arm as a 0/1 array in the order of its rows, scored again from the texts"""

    def __init__(self, d: dict, name: str):
        self.name, self.d, self.rows, self.arms = name, d, d["rows"], list(d["arms"])
        self.steps = np.array([r.get("steps", 0) for r in self.rows])
        self.right = {}
        for a in self.arms:
            c = [d["arms"][a][str(i)] for i in range(len(self.rows))]
            if d["kind"] == "number":
                s = [R86.score_number(o["text"], r["gold"]) for o, r in zip(c, self.rows)]
                bad = [i for i, (o, x) in enumerate(zip(c, s)) if any(o[k] != x[k] for k in x)]
                v = [x["right"] for x in s]
            elif d["kind"] == "story":
                s = [R21.score_free(o["text"], STORY[r["id"]]) for o, r in zip(c, self.rows)]
                bad = [i for i, (o, x) in enumerate(zip(c, s)) if o["right"] != x["lenient"] or o["other"] != x["foil"]]
                v = [x["lenient"] for x in s]
            else:
                bad, v = [], [int(o["z"] > 0) if r["order"] == 0 else int(o["z"] < 0) for o, r in zip(c, self.rows)]
            if bad:
                raise SystemExit(f"{name} {a}: the score differs from the saved one in rows {bad[:5]}")
            self.right[a] = np.array(v, float)
        if d["kind"] == "pick":  # one row per question: right in both orders
            ids = [r["id"] for r in self.rows if r["order"] == 0]
            at = {(r["id"], r["order"]): i for i, r in enumerate(self.rows)}
            self.right = {a: np.array([v[at[(x, 0)]] * v[at[(x, 1)]] for x in ids]) for a, v in self.right.items()}
            self.rows = [{"id": x, "steps": STORY[x]["depth"]} for x in ids]
            self.steps = np.array([r["steps"] for r in self.rows])
        self.deep = name in ("own", "stories", "picks", "check_stories")

    def out(self, a, i):
        return self.d["arms"][a][str(i)]

    def grid(self, a) -> np.ndarray:
        """[60 problems, 3 depths]"""
        key = [r["id"].rsplit("_d", 1)[0] for r in self.rows]
        ids = sorted(set(key))
        g = np.full((len(ids), 3), np.nan)
        for k, s, v in zip(key, self.steps, self.right[a]):
            g[ids.index(k), s - 1] = v
        return g

    def by_step(self, a) -> list:
        return [int(x) for x in np.nansum(self.grid(a), 0)]


def draws(n):
    return np.random.default_rng(SEED).integers(0, n, (NB, n))


def share(x, i) -> list:
    """right under the arm / right intact, with a 95% interval over problems"""
    ix = draws(len(i))
    return [float(x.sum() / i.sum()), *[float(v) for v in np.percentile(x[ix].sum(1) / np.maximum(i[ix].sum(1), 1), [2.5, 97.5])]]


def diff(x, y) -> list:
    """x minus y in questions, with a paired 95% interval"""
    d, ix = x - y, draws(len(x))
    return [float(d.sum()), *[float(v) for v in np.percentile(d[ix].sum(1), [2.5, 97.5])]]


def level(s):
    return "HOLDS" if s >= HOLDS else "FALLS PARTLY" if s >= COLLAPSE else "COLLAPSES"


def main():
    parts, prefix = opt("--parts", RES / "run86_parts"), str(opt("--out", RES / "run86_summary"))
    D = {j: json.load(open(parts / f"{j}_run.json")) for j in ("qwen", "gemmaA", "gemmaB")}
    S = {"Qwen": {n: Set(d, n) for n, d in D["qwen"]["sets"].items()}, "Gemma": {n: Set(d, n) for j in ("gemmaA", "gemmaB") for n, d in D[j]["sets"].items()}}
    lines: list = []

    def say(x=""):
        print(x)
        lines.append(x)

    for j, d in D.items():
        say(f"{j}: {d['model_id']}, lens {d['lens_rev'][:8]}, layers {d['band'][0]}-{d['band'][1]}, {d['wall_s'] / 60:.1f} min on {d['gpu']}, errors {list(d['errors'])}, skipped {d['skipped']}")

    # ------------------------------------------------------------------------------------------------ the checks
    say("\nCHECKS (read before any other ablated number)")
    ok = True

    def line(good, text, must=True):
        nonlocal ok
        if must:
            ok &= bool(good)
        say(f"  {'ok  ' if good else 'FAIL'} {text}")

    then = json.load(open(RES / "run79_parts/qwen27_run.json"))
    st, su = then["stories"], then["sums"]
    old = {"check_stories": {a: {i: st["sets"]["free"]["conds"][b][str(n)]["text_raw"] for n, i in enumerate(st["items"]["ids"])} for a, b in
                             (("intact", "clean"), ("mean", "jin|29-59|k10|chat"), ("zero", "zero|29-59|k10"))},
           "check_sums": {a: {i: su["conds"][b]["prod"][str(k)]["text"] for k, i in enumerate(su["kept"])} for a, b in
                          (("intact", "clean"), ("mean", "jin|29-59"), ("zero", "zero|29-59|k10"))}}
    for n, want in THEN.items():
        s = S["Qwen"][n]
        for a, w in want.items():
            got = int(s.right[a].sum())
            same = sum(s.out(a, i)["text"].strip() == old[n][a][r["id"]].strip() for i, r in enumerate(s.rows))
            line(abs(got - w) <= TOL, f"1  Qwen, {'three-step stories' if n == 'check_stories' else 'harder sums'}, {a}: {got} right (Run 79: {w}); {same} of {len(s.rows)} answers word for word the same")
    for j, d in D.items():
        for k, t in (("zero_vs_library", "zero edit against the library's ablation"), ("mean_vs_earlier_runs", "mean edit against the earlier runs' code"),
                     ("random_vs_zero_length", "random edit's length against the zero edit's")):
            m = {l: v[k]["median"] for l, v in d["edit_check"]["layers"].items()}
            line(len(m) == 3 and max(m.values()) < R86.CHECK_TOL, f"2  {j}, {t}: median relative difference {max(m.values()):.1e} at worst, layers {'/'.join(m)}")
    unread = set()
    for m, sets in S.items():
        for n, s in sets.items():
            if n not in FLOOR:
                continue
            got = s.by_step("intact") if s.deep else [int(s.right["intact"].sum())]
            good = min(got) >= FLOOR[n]
            if not good:
                unread.add((m, n))
            line(good, f"3  {m}, {TITLE[n]}, intact: {got if s.deep else got[0]} of {60 if s.deep else len(s.rows)} (at least {FLOOR[n]})", must=False)
        g = sets["gsm"]
        w = np.mean([R86.score_number(g.out("intact", i)["text"], r["gold"])["with_steps"] for i, r in enumerate(g.rows)])
        line(w <= 0.05, f"4  {m}, GSM8K, intact answers written with steps: {w:.1%} (at most 5%)", must=False)
    say(f"  {'PASSED' if ok else 'FAILED'}")
    if not ok:
        raise SystemExit("\nStopped: check 1 or 2 failed. Find the cause first (LW600_prereg_run86.md).")

    # ------------------------------------------------------------------------------------------------ scores and readings
    out: dict = {"checks": True, "unread": [list(x) for x in unread], "models": {}}
    for m, sets in S.items():
        out["models"][m] = {}
        for n in ("gsm", "own", "stories", "picks", "sums", "easy"):
            if n not in sets:
                continue
            s = sets[n]
            I = s.right["intact"]
            tot = 60 if s.deep else len(I)
            say(f"\n{m.upper()}: {TITLE[n]}" + ("   [intact score under the floor, not read]" if (m, n) in unread else ""))
            o = out["models"][m][n] = {"n": tot, "right": {}, "sizes": s.d["sizes"], "readings": {}}
            for a in s.arms:
                v = s.by_step(a) if s.deep else int(s.right[a].sum())
                o["right"][a] = v
                extra = ""
                if s.d["kind"] == "number":
                    sc = [R86.score_number(s.out(a, i)["text"], r["gold"]) for i, r in enumerate(s.rows)]
                    o.setdefault("right_last", {})[a], o.setdefault("with_steps", {})[a] = sum(x["right_last"] for x in sc), sum(x["with_steps"] for x in sc)
                    o.setdefault("no_number", {})[a] = sum(x["value"] is None for x in sc)
                    extra = f"   last number right {o['right_last'][a]}, with steps {o['with_steps'][a]}, no number {o['no_number'][a]}"
                if s.d["kind"] == "story":
                    o.setdefault("other_chain", {})[a] = Counter(int(r["steps"]) for i, r in enumerate(s.rows) if s.out(a, i)["other"])
                    extra = f"   names the other chain's answer {[o['other_chain'][a].get(k, 0) for k in (1, 2, 3)]}"
                sz = s.d["sizes"].get(a)
                say(f"  {NAMES[a]:32s} {('  /  '.join(f'{x:3d}' for x in v) + f'  of {tot} at 1/2/3 steps') if s.deep else f'{v:3d} of {tot}'}{extra}" + (f"   edit size {sz:.3f}" if sz else ""))
            pick3 = (lambda a: s.grid(a)[:, 2]) if s.deep else (lambda a: s.right[a])  # noqa: B023, E731
            for a in ("mean", "zero"):
                if n == "picks":
                    continue  # no rule
                x, i, r = pick3(a), pick3("intact"), pick3("random")
                sh, ra = share(x, i), diff(r, x)
                lv = level(sh[0])
                sp = "SPECIFIC" if ra[0] >= SPEC * i.sum() and ra[1] > 0 else "NOT SPECIFIC"
                o["readings"][a] = {"share": sh, "level": lv, "random_minus_arm": ra, "specific": sp}
                txt = f"  -> {NAMES[a]}: keeps {sh[0]:.2f} [{sh[1]:.2f}, {sh[2]:.2f}] of the intact score{' at three steps' if s.deep else ''}: {lv}. Random minus this arm {ra[0]:.0f} [{ra[1]:.0f}, {ra[2]:.0f}]: {sp}"
                if s.deep:
                    loss = s.grid("intact") - s.grid(a)
                    e = diff(loss[:, 2], loss[:, 0])
                    o["readings"][a]["extra"] = e
                    if lv != "HOLDS":
                        st_ = "MORE STEPS, MORE LOSS" if e[0] >= MORE and e[1] > 0 else "THE SAME AT EVERY DEPTH" if e[0] < MORE and e[1] <= 0 <= e[2] else "UNCLEAR"
                        o["readings"][a]["steps"] = st_
                        txt += f". Loss at 1/2/3 steps {[int(x) for x in loss.sum(0)]}, three minus one {e[0]:.0f} [{e[1]:.0f}, {e[2]:.0f}]: {st_}"
                say(txt)
            if n == "gsm":
                say("  by number of steps (no rule):")
                for lab, q in (("1-2", s.steps <= 2), ("3", s.steps == 3), ("4+", s.steps >= 4)):
                    c = {a: int(s.right[a][q].sum()) for a in s.arms}
                    o.setdefault("by_steps", {})[lab] = dict(c, n=int(q.sum()))
                    say(f"    {lab:>3} steps, {int(q.sum()):3d} problems: " + ", ".join(f"{a} {v}" for a, v in c.items()) + f"; ablated keeps {c['mean'] / max(c['intact'], 1):.2f}, zero {c['zero'] / max(c['intact'], 1):.2f}, random {c['random'] / max(c['intact'], 1):.2f}")
            if n in ("gsm", "own", "sums", "easy"):
                say("  wrong answers that are another number of the same problem (no rule):")
                for a in s.arms:
                    k = Counter()
                    for i, r in enumerate(s.rows):
                        x = R86.score_number(s.out(a, i)["text"], r["gold"])
                        if x["right"] or x["value"] is None:
                            continue
                        if n == "own":
                            v = OWN[r["id"]]["values"]
                            k["an earlier result or the start" if x["value"] in v[: r["steps"]] else "a later result" if x["value"] in v[r["steps"] + 1:] else "other"] += 1
                        else:
                            k["an earlier result" if x["value"] in [y for y in r["results"] if y is not None and y != float(r["gold"])] else "other"] += 1
                    o.setdefault("wrong", {})[a] = dict(k)
                    say(f"    {NAMES[a]}: {dict(k)}")
    say("\nEDIT SIZES AT THE FIRST TOKEN (edit check, share of the activation's length)")
    for j, d in D.items():
        say(f"  {j}: " + "; ".join(f"layer {l}: zero {v['size_zero_first_token']:.3f} at the first token, {v['size_zero_rest']:.3f} elsewhere, first token {v['norm_first_token'] / v['norm_rest']:.0f} times as long" for l, v in d["edit_check"]["layers"].items()))
    out["wall_min"] = {j: d["wall_s"] / 60 for j, d in D.items()}
    Path(prefix + ".txt").write_text("\n".join(lines) + "\n")
    Path(prefix + ".json").write_text(json.dumps(out, indent=1))
    print(f"\nwritten {prefix}.txt and .json")


if __name__ == "__main__":
    main()
