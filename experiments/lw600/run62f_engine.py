"""Run 62f. Stream the original BF16 Qwen3.6 text blocks through one Colab GPU.
No quantization, no training. Pad only on the right so earlier states cannot
attend to padding. For the primary experiments, natively use all BF16 weights.
"""

import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F
import transformers
from huggingface_hub import hf_hub_download, snapshot_download
from run62f_stories import stories
from safetensors import safe_open
from transformers import AutoTokenizer
from transformers.models.qwen3_5.modeling_qwen3_5 import (
    Qwen3_5DecoderLayer,
    Qwen3_5RMSNorm,
    Qwen3_5TextConfig,
    Qwen3_5TextRotaryEmbedding,
)

T = time.monotonic()
torch.set_grad_enabled(False)
torch.set_num_threads(2)
torch.manual_seed(626)
MODEL = "Qwen/Qwen3.6-27B"
REV = "1cda14dd71a3f47115850eb790f416f165da1cb5"
LENS = "d2527c3cdbaa60dd4b65cbca1604921f044e989a"
D = Path(
    snapshot_download(
        MODEL,
        revision=REV,
        allow_patterns=["*.safetensors", "*.json", "*.jinja", "*.txt"],
        local_files_only=True,
    )
)
DEST = Path("out")
DEST.mkdir(exist_ok=True)
PRE = "model.language_model."
W = json.loads((D / "model.safetensors.index.json").read_text())["weight_map"]
conf = Qwen3_5TextConfig(**json.loads((D / "config.json").read_text())["text_config"])
conf._attn_implementation = "sdpa"
tok = AutoTokenizer.from_pretrained(str(D), local_files_only=True)
DT = torch.bfloat16
assert torch.cuda.is_bf16_supported() and conf.num_hidden_layers == 64
device = "cuda"
rope = Qwen3_5TextRotaryEmbedding(config=conf).to(device)


def log(*a):
    print(round(time.monotonic() - T, 2), *a, flush=True)


def write(name, j):
    tmp = DEST / (name + ".json.tmp")
    tmp.write_text(json.dumps(j, allow_nan=False, indent=1))
    tmp.replace(DEST / (name + ".json"))


def tensor(k, cpu=False):
    with safe_open(D / W[k], framework="pt", device="cpu") as f:
        t = f.get_tensor(k)
        return t if cpu else t.to(device, non_blocking=True)


def layer(i):
    with torch.device("meta"):
        decoder = Qwen3_5DecoderLayer(conf, i)
    p = PRE + f"layers.{i}."
    params = {k[len(p) :]: tensor(k) for k in W if k.startswith(p)}
    assert params["mlp.down_proj.weight"].dtype == DT
    decoder.load_state_dict(params, strict=True, assign=True)
    return decoder.eval()


def block(x, i, mod=None, bs=40):
    decoder = mod if mod is not None else layer(i)
    for start in range(0, x.shape[0], bs):
        h = x[start : start + bs]
        count = len(h)
        if count != bs:
            h = torch.cat((h, h[:1].expand(bs - count, -1, -1)))
        pos = torch.arange(h.shape[1], device=device)[None, :].expand(len(h), -1)
        pe = rope(h, pos.unsqueeze(0).expand(3, -1, -1))
        y = decoder(
            h,
            position_embeddings=pe,
            position_ids=pos,
            attention_mask=None,
            past_key_values=None,
            use_cache=False,
        )
        if isinstance(y, tuple):
            y = y[0]
        x[start : start + bs] = y[:count]
    if (i + 1) % 8 == 0 or i == 0:
        assert torch.isfinite(x).all()
        log(
            "block",
            i,
            tuple(x.shape),
            "gpu max GiB",
            round(torch.cuda.max_memory_allocated() / 2**30, 2),
        )
    return x


def unembed(h):
    norm = Qwen3_5RMSNorm(conf.hidden_size, eps=conf.rms_norm_eps)
    norm.load_state_dict(dict(weight=tensor(PRE + "norm.weight")), assign=True)
    w = tensor("lm_head.weight")
    return torch.cat([F.linear(norm(part), w).float().cpu() for part in h.split(64)])


def lens():
    fp = hf_hub_download(
        "neuronpedia/jacobian-lens",
        "qwen3.6-27b/jlens/Salesforce-wikitext/Qwen3.6-27B_jacobian_lens_n1000.pt",
        revision=LENS,
        local_files_only=True,
    )
    d = torch.load(fp, map_location="cpu", weights_only=True, mmap=True)
    assert int(d["n_prompts"]) == 1000
    return d["J"]


def atom_rows(i, ids):
    J = lens()[i].to(device).float()
    u = tensor("lm_head.weight", cpu=True)[ids].to(device).float()
    gain = 1 + tensor(PRE + "norm.weight").float()
    return F.normalize((u * gain) @ J, dim=-1)


def ids(s):
    return tok.encode(s, add_special_tokens=False)


def label(s):
    forms = {s, s.capitalize(), s.lower()}
    return sorted(
        {t[0] for w in forms for space in ["", " "] if len(t := ids(space + w)) == 1}
    )


def text(s):
    return tok.apply_chat_template(
        [dict(role="user", content=s)],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )


S = stories()
TASKS = ["map0", "map1", "name", "letter"]


def prepare(data):
    rows, read, ends, changes = [], [], [], []
    for s in data:
        batch = []
        length = []
        readers = [
            s["colors"],
            s["colors"],
            s["rooms"],
            [r[0].upper() for r in s["rooms"]],
        ]
        groups = [[label(w) for w in pair] for pair in readers]
        assert all(a and b and not (set(a) & set(b)) for a, b in groups)
        read.append(groups)
        for p in s["prefixes"]:
            for suff in s["suffixes"] + [s["name_suffix"], s["letter_suffix"]]:
                t = text(p + suff)
                before = ids(t[: t.index(p) + len(p)])
                row = ids(t)
                assert (
                    before == row[: len(before)]
                    and tok.decode(before[-1:]) == "Checkpoint"
                )
                assert not any(c in tok.decode(before).lower() for c in s["colors"])
                ends.append(len(before))
                batch.append(row)
                length.append(len(row))
            batch.append(before)
            length.append(len(before))
        e = ends[-1]
        assert all(batch[j][e:] == batch[j + 5][e:] for j in range(4))
        assert all(batch[j][:e] == batch[(j // 5) * 5 + 4] for j in range(10))
        changed = [i for i in range(e) if batch[4][i] != batch[9][i]]
        assert len(changed) == 2 and sorted(batch[4]) == sorted(batch[9])
        changes.append(tuple(changed))
        rows += batch
    assert len(set(ends)) == 1 and len(set(changes)) == 1
    n = max(map(len, rows))
    a = torch.tensor([r + [tok.pad_token_id] * (n - len(r)) for r in rows]).view(
        len(data), 10, n
    )
    last = torch.tensor([len(r) - 1 for r in rows]).view(len(data), 10)
    return a, last, read, ends[0] - 1, changes[0]


X, LAST, GROUPS, SITE, DIFF = prepare(S)
N, TOK = X.shape[0], X.shape[-1]


def positions(key):
    scope = list(range(SITE + 1))
    return dict(
        checkpoint=[SITE],
        tail=scope[DIFF[-1] + 1 :],
        unchanged=[a for a in scope if a not in DIFF],
        prefix=scope,
        mentions=list(DIFF),
        shared_object=[SITE - 3],
        single_target=[DIFF[0]],
    )[key]


def prob(logits, j, task):
    a, b = GROUPS[j][task]
    v = logits.float()
    top = int(v.argmax())
    return dict(
        top=tok.decode([top]),
        winner=0 if top in a else (1 if top in b else -1),
        margin=float(v[b].logsumexp(0) - v[a].logsumexp(0)),
    )


def assess(x, idx):
    # idx rows are (story, opening, task, condition); original color margin always color1 minus color0.
    where = torch.tensor([int(LAST[j, p * 5 + k]) for j, p, k, _ in idx], device=device)
    hh = x[torch.arange(len(idx), device=device), where]
    logits = unembed(hh)
    return [
        dict(story=j, p=p, task=k, condition=c, **prob(v, j, k))
        for (j, p, k, c), v in zip(idx, logits)
    ]


def meta():
    return dict(
        model=MODEL,
        revision=REV,
        lens_revision=LENS,
        torch=str(torch.__version__),
        transformers=transformers.__version__,
        gpu=torch.cuda.get_device_name(),
        dtype=str(DT),
        block_index="zero-based output",
        tokens=TOK,
        site=SITE,
        different=DIFF,
        tasks=TASKS,
        prompt0=text(S[0]["prefixes"][0] + S[0]["suffixes"][0]),
        stories=S,
        score="logsumexp over single-token variants, label 1 minus label 0. Winner is top vocabulary token, -1 denotes neither.",
    )


if __name__ == "__main__":
    log(meta()["gpu"], TOK, SITE, DIFF)
    print(list(W)[0], list(W)[-1])
    print(lens()[32].shape)
    print(atom_rows(32, [ids(" bathroom")[0], ids(" pantry")[0]]).shape)
