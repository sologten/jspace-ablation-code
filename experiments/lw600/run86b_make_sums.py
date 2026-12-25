"""One-digit sums for Run 86's addendum 1 (LW600_prereg_run86_addendum1.md). Writes experiments/lw600/data/run86b_sums_v1.json.

60 sums "(a + b) x c + d" with any mix of plus and minus, asked with one, two and three operations. All numbers are one digit, all three results
are one digit (1 to 9) and different, and no result is written in the question. Two worked examples of the same kind come first.
At most 10 of the 60 full sums share an answer. With two operations the answer can only be 6 or 8, so that depth is easy to guess.
usage: python3 experiments/lw600/run86b_make_sums.py
"""
import json
import random
from collections import Counter
from pathlib import Path

SEED, N, CAP = 861, 60, 10
OUT = Path(__file__).resolve().parent / "data" / "run86b_sums_v1.json"
EXAMPLES = [(5, "-", 3, 3, "+", 1), (1, "+", 3, 2, "-", 5)]
D = range(1, 10)


def results(a, s1, b, c, s2, d):
    r1 = a + b if s1 == "+" else a - b
    return r1, r1 * c, r1 * c + (d if s2 == "+" else -d)


def fits(q):
    r = results(*q)
    return all(1 <= x <= 9 for x in r) and len(set(r)) == 3 and not set(r) & {q[0], q[2], q[3], q[5]}


def text(q, depth):
    a, s1, b, c, s2, d = q
    return f"({a} {s1} {b})" + (f" x {c}" if depth > 1 else "") + (f" {s2} {d}" if depth > 2 else "")


def main():
    pool = [q for a in D for s1 in "+-" for b in D for c in range(2, 10) for s2 in "+-" for d in D if fits(q := (a, s1, b, c, s2, d)) and q not in EXAMPLES]
    random.Random(SEED).shuffle(pool)
    pool.sort(key=lambda q: Counter(results(*x)[2] for x in pool)[results(*q)[2]])  # the rarer answers first, in random order within each
    keep, seen = [], Counter()
    for q in pool:
        if len(keep) < N and seen[results(*q)[2]] < CAP:
            keep.append(q)
            seen[results(*q)[2]] += 1
    assert len(keep) == N and len(set(keep)) == N
    head = "Compute.\n" + "".join(f"{text(q, 3)} = {results(*q)[2]}\n" for q in EXAMPLES)
    items = []
    for i, q in enumerate(sorted(keep)):
        r = results(*q)
        for depth in (1, 2, 3):
            items.append({"id": f"d{i:02d}_d{depth}", "depth": depth, "prompt": head + text(q, depth) + " =", "answer": str(r[depth - 1]), "results": list(r[:depth]), "written": sorted({q[0], q[2], q[3], q[5]})})
    for x in items:  # the rules again, on the finished text
        line = x["prompt"].split("\n")[-1]
        assert eval(line.replace("x", "*").rstrip("= ")) == int(x["answer"]) and all(0 < v < 10 for v in x["results"])
        assert not {str(v) for v in x["results"]} & set(line), line
    OUT.write_text(json.dumps({"seed": SEED, "examples": head, "items": items}, indent=1))
    print(len(items), "questions;", len({x["prompt"] for x in items if x["depth"] == 1}), "different ones with one operation,", len({x["prompt"] for x in items if x["depth"] == 2}), "with two")
    print("answers of the full sums:", dict(sorted(seen.items())))
    print(items[2]["prompt"], "->", items[2]["answer"], items[2]["results"])


if __name__ == "__main__":
    main()
