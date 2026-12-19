"""Run 62h. Paired link exchanges on the Run 21 two-hop stories.

Prompt construction works without CUDA. The model runner reuses 62f's pinned
block engine. It never writes to the model cache or starts a remote job itself.
"""

from collections import Counter
import re
import time

LAYOUTS = ("original", "forward", "reverse", "mirror")
# The first three must be processed before their activations are used in hooks.
ARMS = (
    "A",
    "B",
    "complement",
    "full",
    "names",
    "cross",
    "swap",
    "swap_site",
    "swap_question",
    "push",
    "push2",
    "K",
    "V",
    "KV",
    "Q",
    "K27",
    "K31",
    "K_cross",
    "Q_cross",
    "K_group2",
    "K_except2",
    "K_read",
    "K_out",
    "V_out",
    "restore_K",
    "restore_V",
    "restore_Q",
    "KQ",
    "KQ_cross",
    "KQV",
    "restore_KQ",
)


def replace_word(text, a, b):
    out, n = re.subn(r"(?<!\w)" + re.escape(a) + r"(?!\w)", b, text)
    assert n == 1, (text, a, b)
    return out


def prepare(data, encode, chat):
    """Every B differs from A at two bridge tokens. Match story/order pairs."""
    cases = []
    for s in data["stories"]:
        chains = s["chains"]
        y = [s["answer"], s["foil"]]
        assert y == [chains[i][-1] for i in (s["asked"], 1 - s["asked"])]
        original = s["sentences"]
        pattern = "".join(str(z["link"]) for z in original if z["link"] != 1)
        repaired = "meadow" in s["story"]
        assert not repaired or s["id"] in ("wo01", "wo05", "wo11")
        for layout in LAYOUTS:
            src = 3 if layout == "mirror" else 2
            dst = 5 - src
            seq = original
            if layout != "original":
                order = (2, 3) if layout == "forward" else (3, 2)
                stream = iter(
                    [c for link in order for c in original if c["link"] == link]
                )
                seq = [c if c["link"] == 1 else next(stream) for c in original]

            def make(side, k):
                parts = []
                for z in seq:
                    i, link = z["chain"], z["link"]
                    line = z["text"]
                    # Toggle the first or second link, never both at once for a given bit.
                    if link == src and side:
                        line = replace_word(line, chains[i][2], chains[1 - i][2])
                    if link == dst and k:
                        line = replace_word(line, chains[i][dst], chains[1 - i][dst])
                    parts.append(line.replace("meadow", "field"))
                story = " ".join(parts)
                if layout == "original" and not (side or k or repaired):
                    assert story == s["story"]
                prompt = data["templates"]["FREE_Q"].format(
                    story=story, question=s["questions"]["2"]
                )
                return parts, prompt

            p, txt = make(0, 0)
            full = chat(txt)
            # Require exact token boundaries at each sentence start. The last
            # period may share a token with the two newlines before Question.
            base = encode(full)
            start = full.index(txt)
            bounds = []
            texts = [full[:start]] + [
                full[:start] + " ".join(p[:j]) for j in range(1, 6)
            ]
            texts.append(full[: full.index("Question:", start)])
            for t in texts:
                u = encode(t)
                assert base[: len(u)] == u, (s["id"], t)
                bounds.append(len(u))

            def where(link):
                return [
                    list(range(bounds[j], bounds[j + 1]))
                    for j, z in enumerate(seq)
                    if z["link"] == link
                ]

            source = where(src)
            destination = where(dst)
            pos = []
            read = []
            for link, output in [(src, pos), (dst, read)]:
                for span, z in zip(where(link), [a for a in seq if a["link"] == link]):
                    word = chains[z["chain"]][2].replace("meadow", "field")
                    tok = encode(" " + word)
                    assert len(tok) == 1, (s["id"], word, tok)
                    matches = [i for i in span if base[i] == tok[0]]
                    assert len(matches) == 1, (word, matches, s["id"])
                    output.append(matches[0])
            pairs = [[make(side, k)[1] for k in (0, 1)] for side in (0, 1)]
            ids = [[encode(chat(t)) for t in row] for row in pairs]
            for k in (0, 1):
                a, b = ids[0][k], ids[1][k]
                assert len(a) == len(b) == len(base)
                assert [i for i, (x, w) in enumerate(zip(a, b)) if x != w] == pos
                assert [a[i] for i in pos] == [b[i] for i in reversed(pos)]
                assert [a[i] for i in pos] == [base[i] for i in pos]
            for row in ids:
                changes = [j for j, (a, b) in enumerate(zip(*row)) if a != b]
                assert len(changes) == 2 and all(
                    sum(q in span for q in changes) == 1 for span in destination
                )
                if layout in ("forward", "mirror"):
                    assert row[0][: destination[0][0]] == row[1][: destination[0][0]]
                    if layout == "forward":
                        prefix = " ".join(
                            p[: next(i for i, z in enumerate(seq) if z["link"] == 3)]
                        )
                        assert all(not re.search(r"\b" + w + r"\b", prefix) for w in y)
            cases.append(
                dict(
                    id=s["id"],
                    schema=s["schema"],
                    variant=s["variant"],
                    layout=layout,
                    pattern=pattern,
                    repaired=repaired,
                    labels=y,
                    source_link=src,
                    pos=pos,
                    read=read,
                    source=source,
                    destination=destination,
                    first=bounds[0],
                    question=bounds[-1],
                    bridge_ids=[base[j] for j in pos],
                    prompts=pairs,
                    ids=ids,
                )
            )
    assert len(cases) == 240 and Counter(c["schema"] for c in cases) == dict.fromkeys(
        data["schemas"], 60
    )
    return cases


def run(data):
    t0 = time.monotonic()
    import torch
    import torch.nn.functional as F
    import run62f_engine as e
    import transformers

    torch.set_grad_enabled(False)
    cases = prepare(data, e.ids, e.text)
    dev = e.device
    n = len(cases)
    m = 2 * n
    width = max(len(c["ids"][0][0]) for c in cases)
    # Chunks divide each arm exactly and always contain both mappings.
    bs = 48
    assert m % bs == 0
    arms = list(ARMS)
    print(
        "Validated",
        n,
        "paired cases",
        width,
        "tokens max",
        len(arms),
        "arms",
        flush=True,
    )
    ids = [
        row + [e.tok.pad_token_id] * (width - len(row))
        for side in [0, 1]
        for c in cases
        for row in c["ids"][side]
    ]
    x = torch.tensor(ids, device=dev)

    def per(items):
        return torch.tensor(items, device=dev).repeat_interleave(2, dim=0)

    end = per([len(c["ids"][0][0]) - 1 for c in cases])
    names = per([c["bridge_ids"] for c in cases])
    pos = per([c["pos"] for c in cases])
    read = per([c["read"] for c in cases])
    idx = torch.arange(m, device=dev)
    columns = torch.arange(width, device=dev)[None, :]
    mask = per(
        [
            [int(t in c["source"][0]) - int(t in c["source"][1]) for t in range(width)]
            for c in cases
        ]
    )
    source = mask != 0
    # For the two fully separated early-side tests K_out/V_out expose
    # the entire pre-destination prefix like 62g. Else just the selected clauses.
    external = per(
        [
            [
                t < c["destination"][0][0]
                if c["layout"] in ("forward", "mirror")
                else any(t in x for x in c["source"])
                for t in range(width)
            ]
            for c in cases
        ]
    )
    receive = torch.zeros_like(source)
    receive[idx[:, None], read] = True
    starts = per([c["first"] for c in cases])[:, None]
    qstarts = per([c["question"] for c in cases])[:, None]
    scope = (columns >= starts) & (columns <= end[:, None])
    single = torch.zeros_like(source)
    single[idx[:, None], pos] = True
    unitq = (columns >= qstarts) & (columns <= end[:, None])
    for c in cases:
        a, b = [e.label(w) for w in c["labels"]]
        assert a and b and not set(a) & set(b)
        c["answer_ids"] = [a, b]
    assert all(e.conf.layer_types[i] == "full_attention" for i in [27, 31])
    assert max(end).item() + 1 == width
    h = e.tensor(e.PRE + "embed_tokens.weight")[x]
    for i in range(25):
        e.block(h, i, bs=bs)
    z = h[:m].repeat(len(arms), 1, 1)

    def view(name):
        j = arms.index(name)
        return z[j * m : (j + 1) * m]

    view("B").copy_(h[m:])
    del h

    # Reversed paired endings are always contiguous.
    def across(u):
        return u.unflatten(0, (-1, 2)).flip(1).flatten(0, 1)

    paired = per([c["layout"] in ("forward", "mirror") for c in cases])
    fixed = paired[:, None] & external

    def check_prefix():
        for name in ("A", "B"):
            y = view(name)[fixed]
            assert torch.equal(y, across(view(name))[fixed])

    check_prefix()
    w = e.tensor("lm_head.weight", cpu=True)[names.cpu()].to(dev).float()
    w *= 1 + e.tensor(e.PRE + "norm.weight").float()
    J = e.lens()

    def vectors(i):
        return w @ J[i].to(dev).float()

    def dual(v):
        return torch.linalg.solve(v @ v.transpose(1, 2), v).transpose(1, 2)

    at = idx[:, None], pos
    a = view("A")[at].float()
    d = view("B")[at].float() - a
    v = vectors(24)
    along = (d @ dual(v)) @ v
    edits = {"full": d, "names": along, "complement": d - along, "cross": across(d)}
    for name, vec in edits.items():
        view(name)[at] = (a + vec).to(e.DT)
    assert torch.equal(view("full")[at], view("B")[at])
    assert torch.equal(view("cross")[paired], view("full")[paired])

    # Apply true clean-coordinate exchanges, plus a 61c directional arm
    # on both changed clauses, exchanging each toward its counterpart.
    def clamps(i):
        V = vectors(i)
        unit = F.normalize(V, dim=-1)
        for basis, keys in [
            (V, [("swap", scope, 1), ("swap_site", single, 1)]),
            (unit, [("swap_question", unitq, 2)]),
        ]:
            W = dual(basis)
            clean = view("A").float() @ W
            for key, take, alpha in keys:
                dest = clean + alpha * (clean.flip(-1) - clean)
                y = view(key)
                y0 = y.float()
                y.copy_((y0 + ((dest - y0 @ W) @ basis) * take[:, :, None]).to(e.DT))
        if i <= 39:
            y = view("push")
            coef = y.float() @ unit.transpose(1, 2)
            scale = torch.where(mask > 0, coef[:, :, 0], coef[:, :, 1]) * mask
            dx = scale[:, :, None] * (unit[:, 1:2] - unit[:, :1])
            for key, factor in [("push", 1), ("push2", 2)]:
                h = view(key)
                h.copy_((h.float() + factor * dx).to(e.DT))

    def patch(i):
        check_prefix()
        layer = e.layer(i)
        att = layer.self_attn
        # Capture clean A and B tensors in the first two arm batches.
        cache = {}
        cursor = dict(k=0, v=0, q=0, o=0)

        def exchange(part):
            def hook(module, inputs, out=None):
                y = inputs[0] if part == "o" else out
                left = cursor[part]
                cursor[part] += len(y)
                assert left % m + len(y) <= m
                key = arms[left // m]
                sl = slice(left % m, left % m + len(y))
                if part not in cache:
                    cache[part] = torch.empty(
                        (2, m, width, y.shape[-1]), device=dev, dtype=y.dtype
                    )
                if key in ("A", "B"):
                    cache[part][int(key == "B"), sl] = y
                    return
                a0, b0 = cache[part][:, sl]
                if part == "o":
                    if key == "K_read":
                        y.copy_(torch.where(receive[sl, :, None], y, a0))
                    return
                kinds = {
                    "K": "k",
                    "V": "v",
                    "KV": "kv",
                    "KQ": "kq",
                    "KQ_cross": "kq",
                    "KQV": "kqv",
                    "Q": "q",
                    "K_cross": "k",
                    "Q_cross": "q",
                    "K27": "k" if i == 27 else "",
                    "K31": "k" if i == 31 else "",
                    "K_group2": "k",
                    "K_except2": "k",
                    "K_read": "k",
                    "K_out": "k",
                    "V_out": "v",
                    "restore_K": "k",
                    "restore_KQ": "kq",
                    "restore_Q": "q",
                    "restore_V": "v",
                }
                if part not in kinds.get(key, ""):
                    return
                sel = external[sl] if key.endswith("_out") else source[sl]
                donor = b0
                if key.startswith("restore"):
                    donor = a0
                elif key.endswith("_cross"):
                    donor = (a0.float() + across(b0.float() - a0.float())).to(y.dtype)
                if part == "q":
                    # Query and sigmoid gate interleaved per head. Change Q only.
                    dst = y.view(len(y), width, 24, 512)
                    src = donor.view_as(dst)
                    dst[:, :, :, :256].copy_(
                        torch.where(
                            sel[:, :, None, None],
                            src[:, :, :, :256],
                            dst[:, :, :, :256],
                        )
                    )
                elif key in ("K_group2", "K_except2") and i == 27:
                    dst = y.view(len(y), width, 4, 256)
                    g = torch.arange(4, device=dev) == 2
                    if key == "K_except2":
                        g = ~g
                    dst.copy_(
                        torch.where(
                            sel[:, :, None, None] & g[None, None, :, None],
                            donor.view_as(dst),
                            dst,
                        )
                    )
                else:
                    y.copy_(torch.where(sel[:, :, None], donor, y))

            return hook

        handles = [
            getattr(att, t + "_proj").register_forward_hook(exchange(t)) for t in "kvq"
        ]
        handles.append(att.o_proj.register_forward_pre_hook(exchange("o")))
        try:
            e.block(z, i, layer, bs)
        finally:
            for h in handles:
                h.remove()
        assert set(cursor.values()) == {len(z)}
        for arm in ("K_out", "V_out"):
            y = view(arm)
            y[external] = view("A")[external]

    for key in ("restore_K", "restore_Q", "restore_V", "restore_KQ"):
        view(key).copy_(view("complement"))
    for i in range(24, 64):
        if i in (27, 31):
            patch(i)
        elif i > 24:
            e.block(z, i, bs=bs)
        if i < 60:
            clamps(i)
    end_z = z[torch.arange(len(z), device=dev), end.repeat(len(arms))]
    z = None
    same = torch.equal(
        end_z.view(len(arms), m, -1)[arms.index("full"), paired],
        end_z.view(len(arms), m, -1)[arms.index("cross"), paired],
    )
    logits = e.unembed(end_z)
    print("Scoring", logits.shape, "prefix control", same, flush=True)
    top = logits.argmax(-1).view(len(arms), m).tolist()
    for j, c in enumerate(cases):
        c["scores"] = {}
        for arm, values in zip(arms, logits.split(m)):
            vals = []
            for k in range(2):
                a, b = c["answer_ids"][:: 1 - 2 * k]
                lg = values[2 * j + k]
                t = top[arms.index(arm)][2 * j + k]
                margin = float(lg[b].logsumexp(0) - lg[a].logsumexp(0))
                vals.append(
                    [0 if t in a else 1 if t in b else -1, margin, e.tok.decode([t])]
                )
            c["scores"][arm] = vals
    return dict(
        cases=cases,
        arms=arms,
        same_full_cross_end=same,
        model=e.MODEL,
        revision=e.REV,
        lens=e.LENS,
        torch=str(torch.__version__),
        transformers=transformers.__version__,
        gpu=torch.cuda.get_device_name(),
        dtype=str(e.DT),
        peak_gib=torch.cuda.max_memory_allocated() / 2**30,
        seconds=time.monotonic() - t0,
    )
