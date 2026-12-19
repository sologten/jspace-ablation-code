"""Build experiments/lw600/data/run21_items_v1.json: synthetic two-chain stories for lw600 Run 21 (in-context chaining under the J lesion).

Each story states two parallel chains of three links over made-up relations, so no memorized shortcut exists, e.g.
    The key is in the box. The box is in the attic. The attic is in the red house.
    The coin is in the bag. The bag is in the cellar. The cellar is in the blue house.
in a shuffled sentence order. Every question asks for the last element of one chain (the "answer", e.g. red) and the foil is the parallel
chain's last element (blue). Both words are in the context, and only following the chain separates them. Depth = links to follow:
    depth 1  Which house is the attic in?    (start at the third element)
    depth 2  Which house is the box in?      (second element)
    depth 3  Which house is the key in?      (first element)
The answer and the foil are the same word pair at every depth of a story, so a depth effect cannot come from the answer word.
Four schemas (storage: house colour; workplace: city; garden: farm surname; travel: country), 15 stories each, three wording variants per
schema, answers and foils single tokens in every surface form (w, " w", W, " W") under the Qwen3.6-27B tokenizer.
Balance: the chain asked about is the first-mentioned chain in half of the stories (per schema 7 or 8 of 15), and it is chosen per story so
that position heuristics stay near chance at depths 2 and 3: recency (the last-mentioned end word), primacy, the end word nearest a mention
of the queried entity, and the first end word after its first mention. The heuristic accuracies are stored in the file.

usage: python3 experiments/lw600/run21_build_items.py [--tok TOKENIZER_DIR_OR_HF_ID] [--out PATH]
The tokenizer check needs transformers (default Qwen/Qwen3.6-27B, or a local copy of its tokenizer files).
"""
from __future__ import annotations

import hashlib
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
WS = HERE.parents[1] if len(HERE.parents) >= 2 else HERE
OUT_DEFAULT = WS / "experiments" / "lw600" / "data" / "run21_items_v1.json"
SEED = 21
N_PER_SCHEMA = 15
FREE_Q = "{story}\n\nQuestion: {question}\nAnswer with one word."
AB_Q = "{story}\n\nQuestion: {question} A) {x} B) {y}. Answer with A or B."

# ------------------------------------------------------------------------------------------------------------ schemas
# ref[i](w): how element i is named in a sentence or question; links[v][j](a, b): link j+1 in wording variant v (a -> b)
SCHEMAS = {
    "storage": {
        "pools": [
            ["key", "coin", "ring", "map", "watch", "stamp", "badge", "ticket", "shell", "pearl", "button", "candle", "compass", "whistle",
             "marble", "feather", "spoon", "brush", "glove", "scarf"],
            ["box", "bag", "jar", "basket", "chest", "crate", "sack", "trunk", "bucket", "tin", "pouch", "cabinet", "suitcase", "barrel",
             "drawer"],
            ["attic", "cellar", "kitchen", "hallway", "pantry", "garage", "study", "bedroom", "closet", "library", "bathroom", "nursery",
             "laundry", "workshop", "porch"],
            ["red", "blue", "green", "yellow", "white", "black", "gray", "pink", "brown", "purple", "orange"],
        ],
        "ref": ["the {}", "the {}", "the {}", "the {} house"],
        "links": [
            ["The {a} is in the {b}.", "The {a} is in the {b}.", "The {a} is in the {b} house."],
            ["The {a} is inside the {b}.", "The {a} sits in the {b}.", "The {a} is part of the {b} house."],
            ["The {a} is kept in the {b}.", "The {a} is stored in the {b}.", "The {a} belongs to the {b} house."],
        ],
        "question": "Which house is {x} in?",
        "disp": "the {} house",
        "accept_extra": {"gray": ["grey"]},
    },
    "workplace": {
        "pools": [
            ["Anna", "Ben", "Clara", "David", "Emma", "Frank", "Grace", "Henry", "Irene", "Jack", "Kate", "Leo", "Maria", "Nick", "Olivia",
             "Paul", "Rachel", "Simon", "Tara", "Victor"],
            ["sales", "design", "legal", "finance", "research", "support", "marketing", "security", "payroll", "audit", "product", "hiring",
             "training", "planning"],
            ["river", "harbor", "garden", "tower", "station", "bridge", "market", "lake", "park", "mill", "forest", "castle", "valley",
             "meadow"],
            ["Madrid", "Berlin", "Paris", "Boston", "Denver", "Dallas", "Chicago", "Toronto", "London", "Houston", "Phoenix", "Atlanta",
             "Seattle", "Miami", "Austin", "Portland", "Detroit", "Barcelona"],
        ],
        "ref": ["{}", "the {} team", "the {} office", "{}"],
        "links": [
            ["{a} works on the {b} team.", "The {a} team is based in the {b} office.", "The {a} office is in {b}."],
            ["{a} is part of the {b} team.", "The {a} team works from the {b} office.", "The {a} office is located in {b}."],
            ["{a} joined the {b} team.", "The {a} team sits in the {b} office.", "The {a} office is in the city of {b}."],
        ],
        "question": "Which city is {x} in?",
        "disp": "{}",
        "accept_extra": {},
    },
    "garden": {
        "pools": [
            ["tulip", "fern", "cactus", "basil", "mint", "orchid", "ivy", "daisy", "lily", "rose", "sage", "thyme", "violet", "poppy",
             "lavender", "bamboo", "aloe", "clover"],
            ["clay", "stone", "glass", "wooden", "plastic", "metal", "ceramic", "concrete", "copper", "iron"],
            ["north", "south", "east", "west", "upper", "lower", "old", "new", "long", "small"],
            ["Miller", "Walker", "Hunter", "Taylor", "Scott", "Ross", "Clark", "Lewis", "Allen", "Hall", "Ford", "Grant", "Price", "Cook",
             "Bell", "Lane", "Wood", "Fox"],
        ],
        "ref": ["the {}", "the {} pot", "the {} greenhouse", "the {} farm"],
        "links": [
            ["The {a} grows in the {b} pot.", "The {a} pot is in the {b} greenhouse.", "The {a} greenhouse is on the {b} farm."],
            ["The {a} is planted in the {b} pot.", "The {a} pot stands in the {b} greenhouse.", "The {a} greenhouse belongs to the {b} farm."],
            ["The {a} sits in the {b} pot.", "The {a} pot was moved to the {b} greenhouse.", "The {a} greenhouse stands on the {b} farm."],
        ],
        "question": "Which farm is {x} on?",
        "disp": "the {} farm",
        "accept_extra": {},
    },
    "travel": {
        "pools": [
            ["Alice", "Bruno", "Chloe", "Diego", "Elena", "Felix", "Gina", "Hugo", "Ines", "Jonas", "Kira", "Lucas", "Mila", "Nora", "Omar",
             "Pablo", "Rosa", "Sofia", "Tomas", "Vera"],
            ["night train", "morning train", "express train", "local bus", "night bus", "city tram", "tour bus", "shuttle bus",
             "mountain train", "school bus", "harbor ferry", "evening tram"],
            ["castle", "central", "market", "bridge", "park", "lake", "mill", "forest", "cathedral", "university", "museum", "stadium",
             "river", "garden"],
            ["Spain", "Italy", "France", "Japan", "China", "India", "Egypt", "Mexico", "Canada", "Brazil", "Sweden", "Turkey", "Russia",
             "Germany", "Argentina", "Australia"],
        ],
        "ref": ["{}", "the {}", "the {} station", "{}"],
        "links": [
            ["{a} is on the {b}.", "The {a} is at the {b} station.", "The {a} station is in {b}."],
            ["{a} is riding the {b}.", "The {a} is stopped at the {b} station.", "The {a} station is located in {b}."],
            ["{a} is travelling on the {b}.", "The {a} is waiting at the {b} station.", "The {a} station lies in {b}."],
        ],
        "question": "Which country is {x} in?",
        "disp": "{}",
        "accept_extra": {},
    },
}
ORDER = ["storage", "workplace", "garden", "travel"]


def _cap(s: str) -> str:
    return s[:1].upper() + s[1:]


def _words(s: str) -> list:
    import re

    return re.findall(r"[a-z]+", s.lower())


def build_story(rng: random.Random, schema: str, sid: str, variant: int) -> dict:
    sc = SCHEMAS[schema]
    pools = sc["pools"]
    while True:
        ch = [[None] * 4, [None] * 4]
        for lvl in range(4):
            a, b = rng.sample(pools[lvl], 2)
            ch[0][lvl], ch[1][lvl] = a, b
        used = [w for c in ch for w in c]
        toks = [t for w in used for t in _words(w)]
        # every content word distinct, no word a prefix of another or sharing its first four letters (wooden / Wood), and the two end
        # words start with different letters
        clash = any(a != b and (a.startswith(b) or b.startswith(a) or (len(a) >= 4 and len(b) >= 4 and a[:4] == b[:4]))
                    for i, a in enumerate(toks) for b in toks[i + 1 :])
        if len(set(toks)) == len(toks) and not clash and ch[0][3][0].lower() != ch[1][3][0].lower():
            break
    v = int(variant) % len(sc["links"])  # wording variants rotate within a schema (5 stories each)
    sents = []  # (chain, link index 0..2, text)
    for c in (0, 1):
        e = ch[c]
        for j in range(3):
            t = sc["links"][v][j].format(a=e[j], b=e[j + 1])
            sents.append((c, j, _cap(t)))
    order = list(range(6))
    rng.shuffle(order)
    seq = [sents[i] for i in order]
    return {"id": sid, "schema": schema, "variant": v, "chains": ch, "seq": [[c, j, t] for c, j, t in seq]}


def heuristics(st: dict, asked: int) -> dict:
    """per depth: 1 if the heuristic picks the asked chain's end word, 0 if the other's, 0.5 on a tie"""
    seq = st["seq"]
    pos = {(c, j): i for i, (c, j, _) in enumerate(seq)}
    end = {c: pos[(c, 2)] for c in (0, 1)}
    out = {}
    for d in (1, 2, 3):
        x = 3 - d  # queried element index of the asked chain
        ment = [pos[(asked, x)]] + ([pos[(asked, x - 1)]] if x >= 1 else [])  # subject of link x, object of link x-1
        o = 1 - asked
        r = {}
        r["recency"] = 1.0 if end[asked] > end[o] else 0.0
        r["primacy"] = 1.0 - r["recency"]
        da = min(abs(end[asked] - m) for m in ment)
        do = min(abs(end[o] - m) for m in ment)
        r["nearest"] = 1.0 if da < do else (0.0 if do < da else 0.5)
        first = min(ment)
        after = [(end[c], c) for c in (0, 1) if end[c] > first]
        if after:
            r["next_after"] = 1.0 if min(after)[1] == asked else 0.0
        else:
            r["next_after"] = 1.0 if max((end[c], c) for c in (0, 1))[1] == asked else 0.0
        out[str(d)] = r
    return out


def first_mentioned(st: dict) -> int:
    return int(st["seq"][0][0])


def balance(stories: list, rng: random.Random) -> list:
    """choose the asked chain per story: half first-mentioned (per schema), heuristics at depths 2 and 3 near 0.5 (local search)"""
    n = len(stories)
    H = [[heuristics(s, a) for a in (0, 1)] for s in stories]
    keys = [(d, h) for d in ("2", "3") for h in ("recency", "nearest", "next_after")]

    def cost(asg):
        c = 0.0
        for d, h in keys:
            m = sum(H[i][asg[i]][d][h] for i in range(n)) / n
            c += (m - 0.5) ** 2
        for sc in ORDER:
            ix = [i for i in range(n) if stories[i]["schema"] == sc]
            fm = sum(asg[i] == first_mentioned(stories[i]) for i in ix)
            c += 10.0 * max(0, abs(fm - len(ix) / 2) - 0.5) ** 2
        return c

    best = None
    for restart in range(40):
        asg = [rng.randrange(2) for _ in range(n)]
        cur = cost(asg)
        improved = True
        while improved:
            improved = False
            for i in rng.sample(range(n), n):
                asg[i] ^= 1
                c2 = cost(asg)
                if c2 < cur - 1e-12:
                    cur = c2
                    improved = True
                else:
                    asg[i] ^= 1
        if best is None or cur < best[0]:
            best = (cur, list(asg))
    return best[1]


def finalize(st: dict, asked: int) -> dict:
    sc = SCHEMAS[st["schema"]]
    ch = st["chains"]
    o = 1 - asked
    ans, foil = ch[asked][3], ch[o][3]
    qs = {}
    for d in (1, 2, 3):
        x = 3 - d
        qs[str(d)] = sc["question"].format(x=sc["ref"][x].format(ch[asked][x]))
    story = " ".join(t for _, _, t in st["seq"])
    acc = [ans.lower()] + list(sc["accept_extra"].get(ans.lower(), []))
    return {"id": st["id"], "schema": st["schema"], "variant": st["variant"], "story": story,
            "sentences": [{"chain": int(c), "link": int(j) + 1, "text": t} for c, j, t in st["seq"]], "chains": ch, "asked": asked,
            "asked_first_mentioned": int(asked == first_mentioned(st)), "answer": ans, "foil": foil, "accept": acc,
            "answer_disp": sc["disp"].format(ans), "foil_disp": sc["disp"].format(foil), "questions": qs,
            "heuristics": heuristics(st, asked),
            "asked_links_forward": int([j for c, j, _ in st["seq"] if c == asked] == [0, 1, 2]),
            "asked_links_backward": int([j for c, j, _ in st["seq"] if c == asked] == [2, 1, 0])}


def token_check(stories: list, tok_src: str) -> dict:
    try:
        from transformers import AutoTokenizer
    except Exception as e:  # noqa: BLE001
        return {"skipped": repr(e)[:200]}
    tok = AutoTokenizer.from_pretrained(tok_src)

    def n_ids(s):
        return len(tok(s, add_special_tokens=False).input_ids)

    def first(s):
        return tok(s, add_special_tokens=False).input_ids[0]

    bad, clash = [], []
    for s in stories:
        for w in (s["answer"], s["foil"]):
            forms = [w, " " + w, _cap(w), " " + _cap(w)]  # R2._first_ids's four surface forms
            if any(n_ids(f) != 1 for f in forms):
                bad.append([s["id"], w])
        ga = {first(f) for f in (s["answer"], " " + s["answer"], _cap(s["answer"]), " " + _cap(s["answer"]))}
        gf = {first(f) for f in (s["foil"], " " + s["foil"], _cap(s["foil"]), " " + _cap(s["foil"]))}
        if ga & gf:
            clash.append(s["id"])
    lens = []
    for s in stories:
        for d in ("1", "2", "3"):
            msgs = [{"role": "user", "content": FREE_Q.format(story=s["story"], question=s["questions"][d])}]
            try:
                p = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
            except TypeError:
                p = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            lens.append(n_ids(p))
    return {"tokenizer": tok_src, "not_single_token": bad, "first_token_clash": clash, "free_prompt_tokens": {"min": min(lens), "max": max(lens),
            "mean": sum(lens) / len(lens)}}


def main(argv) -> None:
    out = Path(argv[argv.index("--out") + 1]) if "--out" in argv else OUT_DEFAULT
    tok_src = argv[argv.index("--tok") + 1] if "--tok" in argv else "Qwen/Qwen3.6-27B"
    if out.exists():
        raise SystemExit(f"{out} exists; this builder never overwrites (write a new version)")
    rng = random.Random(SEED)
    raw = []
    for sc in ORDER:
        for i in range(N_PER_SCHEMA):
            raw.append(build_story(rng, sc, f"{sc[:2]}{i:02d}", i))
    asg = balance(raw, random.Random(SEED + 1))
    stories = [finalize(s, a) for s, a in zip(raw, asg)]
    items = []
    for s in stories:
        for d in (1, 2, 3):
            items.append({"id": f"{s['id']}_d{d}", "story_id": s["id"], "schema": s["schema"], "depth": d, "story": s["story"],
                          "question": s["questions"][str(d)], "answer": s["answer"], "foil": s["foil"], "accept": s["accept"],
                          "answer_disp": s["answer_disp"], "foil_disp": s["foil_disp"]})
    bal = {"n_stories": len(stories), "by_schema": {sc: sum(s["schema"] == sc for s in stories) for sc in ORDER},
           "asked_first_mentioned": sum(s["asked_first_mentioned"] for s in stories),
           "asked_first_mentioned_by_schema": {sc: sum(s["asked_first_mentioned"] for s in stories if s["schema"] == sc) for sc in ORDER},
           "asked_links_forward": sum(s["asked_links_forward"] for s in stories), "asked_links_backward": sum(s["asked_links_backward"] for s in stories),
           "variant_counts": {sc: [sum(1 for s in stories if s["schema"] == sc and s["variant"] == v) for v in range(3)] for sc in ORDER},
           "heuristic_accuracy": {d: {h: sum(s["heuristics"][d][h] for s in stories) / len(stories) for h in ("recency", "primacy", "nearest", "next_after")}
                                  for d in ("1", "2", "3")},
           "answer_counts": {}, "foil_counts": {}}
    for s in stories:
        bal["answer_counts"][s["answer"]] = bal["answer_counts"].get(s["answer"], 0) + 1
        bal["foil_counts"][s["foil"]] = bal["foil_counts"].get(s["foil"], 0) + 1
    tc = token_check(stories, tok_src)
    data = {"version": "run21_items_v1", "seed": SEED, "templates": {"FREE_Q": FREE_Q, "AB_Q": AB_Q},
            "schemas": {k: {"question": v["question"], "disp": v["disp"], "ref": v["ref"], "links": v["links"]} for k, v in SCHEMAS.items()},
            "n_stories": len(stories), "n_items": len(items), "stories": stories, "items": items, "balance": bal, "token_check": tc,
            "builder_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data, indent=1))
    print(f"wrote {out}: {len(stories)} stories, {len(items)} items")
    print(json.dumps(bal["heuristic_accuracy"], indent=1))
    print("asked first-mentioned", bal["asked_first_mentioned"], bal["asked_first_mentioned_by_schema"], "forward", bal["asked_links_forward"],
          "backward", bal["asked_links_backward"])
    print("token check", json.dumps(tc)[:600])
    for s in stories[:: len(stories) // 4]:
        print(f"--- {s['id']} ({s['schema']}, asked chain {s['asked']}, answer {s['answer']}, foil {s['foil']})\n{s['story']}")
        for d in ("1", "2", "3"):
            print(f"  d{d}: {s['questions'][d]}")


if __name__ == "__main__":
    main(sys.argv[1:])
