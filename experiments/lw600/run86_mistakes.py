"""What do ablated Gemma's wrong story answers look like? Counted after seeing the answers, so not part of any plan.
usage (workspace root): python3 experiments/lw600/run86_mistakes.py      reads the raw answers of Runs 86, 86c and 86d, writes results/lw600/run86_mistakes.txt
"""
import json
import random
import re
from pathlib import Path

WS = Path(__file__).resolve().parents[2]
PARTS = WS / "results/lw600/run86_parts"
ITEMS = {x["id"]: x for x in json.loads((WS / "experiments/lw600/data/run21_items_v1.json").read_text())["items"]}
FILLER = {"the", "okay", "let", "i", "a"}  # words ablated Gemma starts many answers with


def first_word(text):
    text = re.sub(r"</?[a-zA-Z][a-zA-Z0-9]*>?", "  ", text)  # formatting tags such as <b>
    return next((w.lower() for w in re.findall(r"[A-Za-zÀ-ÿ]+", text) if w.lower() not in FILLER), "")


def count(name, sets, arm):
    wrong = [(first_word(s["arms"][arm][str(i)]["text"]), ITEMS[r["id"]], r["steps"], s["arms"][arm][str(i)]["other"])
             for s in sets for i, r in enumerate(s["rows"]) if not s["arms"][arm][str(i)]["right"]]
    right = sum(w[:1] == it["answer"][0].lower() for w, it, _, _ in wrong)
    other = sum(w[:1] == it["foil"][0].lower() for w, it, _, _ in wrong)
    rng, chance = random.Random(0), []
    for _ in range(2000):  # each answer scored against another wrong question of the same number of steps
        n = 0
        for st in {x[2] for x in wrong}:
            part = [x for x in wrong if x[2] == st]
            n += sum(a[0][:1] == b[1]["answer"][0].lower() for a, b in zip(part, rng.sample(part, len(part))))
        chance.append(n)
    return (f"{name:44s} wrong {len(wrong):4d} | start with the right first letter {right:3d} (shuffled {sum(chance) / len(chance):.1f}, highest of 2000 {max(chance)})"
            f" | with the first letter of the story's other answer {other:2d} | name the other answer {sum(x[3] for x in wrong):2d}")


def main():
    load = lambda f: json.loads((PARTS / f"{f}_run.json").read_text())["sets"]
    a, c, d = load("gemmaA")["stories"], load("gemmaC")["stories"], load("gemmaD")
    out = ["GEMMA, WRONG WRITTEN STORY ANSWERS (180 questions, 120 in the longer run)",
           count("mean reset", [a], "mean"), count("random control", [a], "random"),
           count("mean reset, up to 16 tokens, other batches", [d["long1"], d["long3"]], "mean"),
           count("a tenth of the mean reset", [c], "mean@0.1")]
    (WS / "results/lw600/run86_mistakes.txt").write_text("\n".join(out) + "\n", encoding="utf8")
    print("\n".join(out))


main()
