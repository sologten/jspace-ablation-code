"""Factual counterpart to the 62h transplant. No model imports during setup.

The edit is once, after block 24, at exactly the prompt tokens that differ.
Arm suffixes _K, _V and _KV reset the indicated clean recipient projection
at description positions in 27 and 31. _all_ extends the blocks, _prior_
also extends the span to every earlier token (as in the 62g recall test).
"""

import hashlib
import json
import time
from collections import defaultdict
from pathlib import Path

READERS = ("fact", "pick0", "pick1")
TRANSPLANTS = ("full", "complement", "desc_full", "desc_complement")
RESTORES = {
    f"{base}_{scope}{kind}": (base, scope, kind)
    for base in TRANSPLANTS
    for scope in ("", "all_", "prior_")
    for kind in ("K", "V", "KV")
    if not base.startswith("desc_") or not scope
}
ARMS = ("A", "B", "full", "complement", "names", "swap", "swap_site",
        "push", "push2", "K", "V", "KV", "desc_full", "desc_complement", *RESTORES)
EARLY = (27, 31)
FALLBACK = {"United States": "America", "United Kingdom": "Britain",
            "Czech Republic": "Czech", "New Zealand": "Zealand"}


def get_data():
    root = Path(__file__).resolve().parents[2]
    paths = {
        "items": "results/lw600/run62g/recall_items.json",
        "readers": "results/lw600/run62g/recall_readers.json",
        "people": "experiments/lw600/data/run57_rows_v1.json",
    }
    raw = {k: (root / f).read_bytes() for k, f in paths.items()}
    data = {k: json.loads(v) for k, v in raw.items()}
    data["input_sha256"] = {paths[k]: hashlib.sha256(v).hexdigest() for k, v in raw.items()}
    data["readers"] = [r for r in data["readers"]["rows"] if r["task"] == "fact"]
    data["people"] = data["people"]["pairs"]
    return data


def pairs(data):
    """All equal-length original pairs, plus a cycle within each compatible set.

    Original data order determines the next donor, independently of outcomes.
    Retain a given directed pair only once and mark membership of both sets.
    """
    items, readers = data["items"], data["readers"]
    buckets = defaultdict(list)
    original = set()
    for i, (x, r) in enumerate(zip(items, readers)):
        assert i == r["j"] and items[r["donor"]]["bridge"] == x["bp"]
        buckets[x["category"], len(r["ids"])].append(i)
        if len(readers[r["donor"]]["ids"]) == len(r["ids"]):
            original.add((i, r["donor"]))
    cycle = {(i, ids[(p + 1) % len(ids)]) for ids in buckets.values()
             if len(ids) > 1 for p, i in enumerate(ids)}
    assert len(items) == len(readers) == 77 and len(original) == 11 and len(cycle) == 67
    for i, j in sorted(original | cycle):
        a, b = items[i], items[j]
        assert a["category"] == b["category"] and a["rel"]["q"] == b["rel"]["q"]
        yield dict(
            id=f"recall_{i}_{j}", category=a["category"], family="recall",
            original=(i, j) in original, cycle=(i, j) in cycle, indices=[i, j],
            cluster=f"{a['category']}_{len(readers[i]['ids'])}",
            desc=[a["desc"], b["desc"]], question=a["rel"]["q"],
            bridge=[a["bridge"], b["bridge"]],
            answers=[a["rel"]["answer"], b["rel"]["answer"]],
            accept=[a["rel"]["accept"], b["rel"]["accept"]],
        )
    assert len(data["people"]) == 96
    for p in data["people"]:
        assert p["a"]["rel"] == "was born" and p["b"]["rel"] == "died"
        for direction in ("ab", "ba"):
            # Use the same answer template, with just the relation word changing.
            yield dict(
                id=p["pair_id"] + direction[0], family="birth_death",
                category="birth" if direction == "ab" else "death",
                cluster=p["pair_id"], question="The capital of {X} is ___.",
                desc=[f"the country of {p['cue']}'s " + ("birth" if s == "a" else "death")
                      for s in direction],
                bridge=[p[s]["bridge"] for s in direction],
                answers=[p[s]["answer"] for s in direction],
                accept=[p[s]["accept"] for s in direction],
            )


def prepare(data, encode, chat, decode):
    """Pure CPU preparation. Verify alignment and keep each option fixed across A/B."""
    def targets(words):
        # Match run62g_recall.tokens, including first subwords.
        w = {x.split()[0] for x in words}
        ts = {encode(p + f)[0] for x in w for f in (x, x.lower(), x.capitalize(), x.upper())
              for p in ("", " ")}
        return {t for t in ts if decode([t]).strip()}

    def letter(w):
        return {ids[0] for p in ("", " ") for f in (w, w.lower())
                if len(ids := encode(p + f)) == 1}

    cases = []
    for c in pairs(data):
        raw = [encode(" " + w) for w in c["bridge"]]
        c["single"] = all(len(t) == 1 for t in raw)
        # As in 61c, any fallback is excluded from the strict subset.
        c["bridge_ids"] = [
            encode(" " + FALLBACK[w])[0] if len(t) > 1 and w in FALLBACK else t[0]
            for w, t in zip(c["bridge"], raw)
        ]
        assert len(set(c["bridge_ids"])) == 2
        a, b = [targets([ans, *aliases]) for ans, aliases in zip(c["answers"], c["accept"])]
        labels = [sorted(a - b), sorted(b - a)]
        assert all(labels), c
        ab = [sorted(letter(w)) for w in ("A", "B")]
        c["rows"] = []
        for reader in READERS:
            if reader == "fact":
                suffix = "\nFill in the blank. Reply with the missing word only."
                accepted = labels
            else:
                order = 1 if reader == "pick0" else -1
                u, v = c["answers"][::order]
                suffix = f" A) {u} B) {v}. Answer with A or B."
                accepted = ab[::order]
            users = [c["question"].format(X=d) + suffix for d in c["desc"]]
            prompts = [chat(u) for u in users]
            ids = [encode(p) for p in prompts]
            assert len(ids[0]) == len(ids[1]), (c["id"], users)
            positions = [i for i, (s, t) in enumerate(zip(*ids)) if s != t]
            assert positions and (c["family"] == "recall" or len(positions) == 1)

            def span(text, word):
                start = text.index(" " + word)
                before = encode(text[:start])
                through = encode(text[:start + 1 + len(word)])
                assert through[:len(before)] == before
                assert encode(text)[:len(through)] == through
                return [len(before), len(through)]

            bounds = [span(p, d) for p, d in zip(prompts, c["desc"])]
            assert bounds[0] == bounds[1]
            start, end = bounds[0]
            assert start <= positions[0] <= positions[-1] < end < len(ids[0])
            skip = []
            if reader != "fact":
                # Locate the printed options, not their possible occurrence in a clue.
                for key, word in [(" A) ", u), (" B) ", v)]:
                    text = prompts[0]
                    lo = text.index(key, text.index(users[0])) + len(key) - 1
                    hi = lo + 1 + len(word)
                    first = len(encode(text[:lo]))
                    # A period may merge with a final abbreviation. Cover the
                    # entire option by locating the next token boundary.
                    while encode(text[:hi]) != ids[0][:len(encode(text[:hi]))]:
                        hi += 1
                        assert hi <= len(text)
                    assert encode(text[:lo]) == ids[0][:first]
                    skip.extend(range(first, len(encode(text[:hi]))))
            if reader == "fact" and c["family"] == "recall":
                assert ids == [data["readers"][j]["ids"] for j in c["indices"]]
            c["rows"].append(dict(reader=reader, users=users, ids=ids, pos=positions,
                                  desc_span=bounds[0], skip=skip, labels=accepted))
        assert len({tuple(r["pos"]) for r in c["rows"]}) == 1
        end = c["rows"][0]["desc_span"][1]
        for side in (0, 1):
            assert all(r["ids"][side][:end] == c["rows"][0]["ids"][side][:end]
                       for r in c["rows"])
        cases.append(c)
    assert len(cases) == 268
    return cases


def run(data):
    import torch
    import run62f_engine as e
    import transformers

    t0 = time.monotonic()
    torch.set_grad_enabled(False)
    cases = prepare(data, e.ids, e.text, e.tok.decode)
    rows = [r for c in cases for r in c["rows"]]
    dev = e.device
    n = len(rows)
    width = max(len(r["ids"][0]) for r in rows)
    bs = 48
    # Put each arm on a batch boundary for the K/V hooks. Discard padded rows.
    m = ((n + bs - 1) // bs) * bs
    print("Aligned prompts", n, "max length", width, "arms", len(ARMS), flush=True)
    padded = rows + [rows[0]] * (m - n)
    tokens = [
        r["ids"][side] + [e.tok.pad_token_id] * (width - len(r["ids"][side]))
        for side in (0, 1) for r in padded
    ]
    x = torch.tensor(tokens, device=dev)
    ends = torch.tensor([len(r["ids"][0]) - 1 for r in padded], device=dev)
    pair = [c["bridge_ids"] for c in cases for _ in c["rows"]]
    pair.extend([pair[0]] * (m - n))
    col = torch.arange(width, device=dev)[None, :]
    bounds = torch.tensor([r["desc_span"] for r in padded], device=dev)
    desc = (col >= bounds[:, :1]) & (col < bounds[:, 1:])
    prior = col < ends[:, None]
    site = x[:m] != x[m:]
    assert not (site & ~desc).any()
    scope = torch.tensor([
        [r["desc_span"][0] <= j < len(r["ids"][0]) and j not in r["skip"]
         for j in range(width)] for r in padded
    ], device=dev)
    layers = [i for i in range(25, 64) if e.conf.layer_types[i] == "full_attention"]
    assert layers[:2] == list(EARLY)
    z = e.tensor(e.PRE + "embed_tokens.weight")[x]
    for i in range(25):
        e.block(z, i, bs=bs)
    h = z[:m].repeat(len(ARMS), 1, 1)

    def view(arm):
        j = ARMS.index(arm)
        return h[j * m:(j + 1) * m]

    view("B").copy_(z[m:])
    del z
    w = e.tensor("lm_head.weight", cpu=True)[torch.tensor(pair)].to(dev).float()
    w *= (1 + e.tensor(e.PRE + "norm.weight").float())
    lens = e.lens()

    def dual(v):
        return torch.linalg.solve(v @ v.transpose(1, 2), v).transpose(1, 2)

    def initialize():
        v = w @ lens[24].to(dev).float()
        a = view("A").float()
        diff = view("B").float() - a
        along = (diff @ dual(v)) @ v
        rest = diff - along
        view("full")[site] = view("B")[site]
        view("desc_full")[desc] = view("B")[desc]
        for arm, delta, selected in [
            ("complement", rest, site), ("names", along, site),
            ("desc_complement", rest, desc),
        ]:
            view(arm).copy_((a + delta * selected[:, :, None]).to(e.DT))
        assert torch.equal(view("full")[site], view("B")[site])
        assert torch.equal(view("desc_full")[desc], view("B")[desc])
        for key, (base, _, _) in RESTORES.items():
            view(key).copy_(view(base))
        # Verify all three readers see the same states at every source position.
        for key in ("A", "B", "full", "complement", "names", "desc_complement"):
            triple = view(key)[:n].view(len(cases), 3, width, -1)
            mask = desc[:n:3]
            for r in (1, 2):
                assert torch.equal(triple[:, 0][mask], triple[:, r][mask]), key
        for k, selected in [("site", site), ("desc", desc)]:
            def length(u):
                return ((u.square().sum(-1) * selected).sum(-1)).sqrt()
            table = torch.stack([length(diff), length(along), length(rest)], dim=1).cpu()
            for j, c in enumerate(cases):
                c[k + "_norm_full_names_complement"] = table[3*j].tolist()

    def clamps(i):
        v = w @ lens[i].to(dev).float()
        inverse = dual(v)
        target = (view("A").float() @ inverse).flip(-1)
        for key, selected in [("swap", scope), ("swap_site", site)]:
            h0 = view(key).float()
            delta = (target - h0 @ inverse) @ v
            view(key).copy_((h0 + delta * selected[:, :, None]).to(e.DT))
        if i < 40:
            # 61c dose schedule from the ongoing 1x push, reused at 2x.
            unit = torch.nn.functional.normalize(v, dim=-1)
            a = view("push").float() @ unit[:, 0:1].transpose(1, 2)
            d = a * (unit[:, 1:2] - unit[:, 0:1]) * desc[:, :, None]
            for key, scale in (("push", 1), ("push2", 2)):
                view(key).copy_((view(key).float() + scale * d).to(e.DT))

    def patch(i):
        layer = e.layer(i)
        cache, cursor = {}, dict(K=0, V=0)

        def exchange(kind):
            def hook(module, inputs, y):
                left = cursor[kind]
                cursor[kind] += len(y)
                assert left % m + len(y) <= m
                key = ARMS[left // m]
                sl = slice(left % m, left % m + len(y))
                if key in ("A", "B"):
                    if key == "A" and left == 0:
                        cache[kind] = torch.empty((2, m, width, y.shape[-1]),
                                                  dtype=y.dtype, device=dev)
                    cache[kind][int(key == "B"), sl] = y
                    return
                if key in RESTORES:
                    _, span, what = RESTORES[key]
                    if kind not in what or (span == "" and i not in EARLY):
                        return
                    sel = prior if span == "prior_" else desc
                    donor = 0
                elif key in ("K", "V", "KV") and kind in key and i in EARLY:
                    sel, donor = desc, 1
                else:
                    return
                y.copy_(torch.where(sel[sl, :, None], cache[kind][donor, sl], y))
            return hook

        handles = [
            getattr(layer.self_attn, k.lower() + "_proj").register_forward_hook(exchange(k))
            for k in ("K", "V")
        ]
        try:
            e.block(h, i, layer, bs=bs)
        finally:
            for handle in handles:
                handle.remove()
        assert set(cursor.values()) == {len(h)}

    initialize()
    for i in range(24, 64):
        if i in layers:
            patch(i)
        elif i > 24:
            e.block(h, i, bs=bs)
        if i < 60:
            clamps(i)
    final = h[torch.arange(len(h), device=dev), ends.repeat(len(ARMS))]
    h = None
    final = final.view(len(ARMS), m, -1)[:, :n]
    for r in rows:
        r["scores"] = {}
    # Keep the vocabulary-wide logits on CPU for only two arms at a time.
    for start in range(0, len(ARMS), 2):
        logits = e.unembed(final[start:start+2].flatten(0, 1))
        tops = logits.argmax(-1).view(-1, n).tolist()
        for name, block, best in zip(ARMS[start:start+2], logits.split(n), tops):
            for r, v, t in zip(rows, block, best):
                a, b = r["labels"]
                r["scores"][name] = [
                    0 if t in a else 1 if t in b else -1,
                    float(v[b].logsumexp(0) - v[a].logsumexp(0)),
                    e.tok.decode([t]), t,
                ]
        del v, block, logits
    return dict(
        cases=cases, arms=list(ARMS), input_sha256=data["input_sha256"],
        model=e.MODEL, revision=e.REV, lens=e.LENS, layers=layers,
        torch=str(torch.__version__), transformers=transformers.__version__, dtype=str(e.DT),
        gpu=torch.cuda.get_device_name(), peak_gib=torch.cuda.max_memory_allocated()/2**30,
        seconds=time.monotonic()-t0, prefix_checked=True,
    )
