"""Run 86's own word problems (LW600_prereg_run86.md, question set 2). Writes experiments/lw600/data/run86_problems_v1.json.

60 problems, 15 of each kind (things owned, prices, ropes, floors). Each states a starting number and three changes, in order, and is asked
about the first, the second and the third result: the same text at one, two and three steps.
Rules, checked again at the end:
  every number and every result is a single digit (1 to 9), so each has a token and a J-vector of its own;
  the starting number and the three results are four different numbers;
  none of the three results is written anywhere in the problem;
  each problem has at least one change up and one change down.
usage: python3 experiments/lw600/run86_make_problems.py
"""
from __future__ import annotations

import json
import random
import re
from collections import Counter
from pathlib import Path

SEED, PER_KIND = 86, 15
OUT = Path(__file__).resolve().parent / "data" / "run86_problems_v1.json"
NAMES = ["Ana", "Ben", "Cara", "Dan", "Ella", "Finn", "Gina", "Hugo", "Iris", "Jack", "Kate", "Liam", "Mia", "Noah", "Olga", "Paul", "Rosa", "Sam", "Tina", "Will"]
THINGS = ["pens", "stickers", "marbles", "apples", "coins", "books", "shells", "stamps", "cookies", "buttons", "cards", "balloons", "pencils", "plums", "keys"]
GOODS = ["pen", "cup", "book", "hat", "ball", "lamp", "kite", "bag", "toy", "plant", "brush", "mug", "scarf", "comb", "torch"]
COLORS = ["red", "blue", "green", "yellow", "black", "white", "brown", "gray", "purple", "pink"]
ROOMS = ["gym", "library", "cafe", "office", "lab", "kitchen", "studio", "workshop", "archive", "clinic", "salon", "bank", "museum", "theater", "pharmacy"]

KINDS = {
    "own": {"who": NAMES, "start": "{b} has {n} {t}.", "+": "{b} has {n} more {t} than {a}.", "-": "{b} has {n} fewer {t} than {a}.",
            "2": "{b} has twice as many {t} as {a}.", "q": "How many {t} does {b} have?"},
    "price": {"who": GOODS, "start": "A {b} costs ${n}.", "+": "A {b} costs ${n} more than a {a}.", "-": "A {b} costs ${n} less than a {a}.",
              "2": "A {b} costs twice as much as a {a}.", "q": "How many dollars does a {b} cost?"},
    "rope": {"who": COLORS, "start": "The {b} rope is {n} meters long.", "+": "The {b} rope is {n} meters longer than the {a} rope.",
             "-": "The {b} rope is {n} meters shorter than the {a} rope.", "2": "The {b} rope is twice as long as the {a} rope.", "q": "How many meters long is the {b} rope?"},
    "floor": {"who": ROOMS, "start": "The {b} is on floor {n}.", "+": "The {b} is {n} floors above the {a}.", "-": "The {b} is {n} floors below the {a}.",
              "q": "Which floor is the {b} on?"},
}


def step(rng, v: int, ops: str):
    """one change: (sign, its number, the new value), or None if the draw does not fit"""
    op = rng.choice(ops)
    if op == "2":
        return ("2", None, 2 * v) if 2 * v <= 9 else None
    n = rng.randint(2, 7)
    w = v + n if op == "+" else v - n
    return (op, n, w) if 1 <= w <= 9 else None


def draw(rng, ops: str):
    while True:
        v = [rng.randint(2, 9)]
        steps = []
        while len(steps) < 3:
            s = step(rng, v[-1], ops)
            if s is None:
                break
            steps.append(s)
            v.append(s[2])
        if len(steps) < 3:
            continue
        written = {v[0]} | {s[1] for s in steps if s[1]}
        signs = {s[0] for s in steps}
        if len(set(v)) == 4 and not set(v[1:]) & written and "-" in signs and signs & {"+", "2"}:
            return v, steps


def main():
    rng = random.Random(SEED)
    items, seen = [], set()
    for kind, K in KINDS.items():
        things = rng.sample(THINGS, PER_KIND)
        for j in range(PER_KIND):
            while True:
                v, steps = draw(rng, "+-2" if "2" in K else "+-")
                if (v[0], tuple(steps)) not in seen:
                    seen.add((v[0], tuple(steps)))
                    break
            who = rng.sample(K["who"], 4)
            text = [K["start"].format(b=who[0], n=v[0], t=things[j])]
            text += [K[op].format(a=who[i], b=who[i + 1], n=n, t=things[j]) for i, (op, n, _) in enumerate(steps)]
            pid = f"{kind}{j:02d}"
            for d in (1, 2, 3):
                items.append({"id": f"{pid}_d{d}", "problem_id": pid, "kind": kind, "depth": d, "story": " ".join(text), "question": K["q"].format(b=who[d], t=things[j]),
                              "answer": str(v[d]), "values": v, "signs": "".join(s[0] for s in steps)})
    for it in items:  # the rules again, from the text itself
        nums = {int(x) for x in re.findall(r"\d+", it["story"] + it["question"])}
        assert max(nums) <= 9 and len(set(it["values"])) == 4 and all(1 <= x <= 9 for x in it["values"])
        assert not nums & set(it["values"][1:]), it
        assert it["answer"] == str(it["values"][it["depth"]])
        x = it["values"][0]  # recompute the results from the sentences
        for sent, want in zip(it["story"].split(". ")[1:], it["values"][1:]):
            n = re.search(r"\d+", sent)
            x = 2 * x if "twice" in sent else x + int(n.group()) * (-1 if re.search("fewer|less|shorter|below", sent) else 1)
            assert x == want, (it["story"], x, want)
    assert len(items) == 180 and len({it["story"] for it in items}) == 60
    OUT.write_text(json.dumps({"version": "run86_problems_v1", "seed": SEED, "items": items}, indent=1))
    print(f"{OUT.name}: {len(items)} questions on {len({it['problem_id'] for it in items})} problems")
    for d in (1, 2, 3):
        c = Counter(it["answer"] for it in items if it["depth"] == d)
        print(f"  {d} step(s): right answers {dict(sorted(c.items()))}; most common {max(c.values())} of 60")
    print("  kinds of change at each step:", [dict(Counter(it["signs"][i] for it in items if it["depth"] == 1)) for i in range(3)])
    for k in KINDS:
        it = next(x for x in items if x["kind"] == k and x["depth"] == 3)
        print(f"  {it['id']}: {it['story']} {it['question']} -> {it['answer']}")


if __name__ == "__main__":
    main()
