"""Clean, strictly un-shortcuttable `entity_to_number_strict` test (chat format, gen4_norm):
Every prompt asks for the exact letter count of a hidden intermediate entity
(e.g., "How many letters are in the capital of France?" -> "Paris" -> "5"),
so the model cannot shortcut from a category cue (unlike "arachnid -> 8") and
every answer is a single digit ("3".."7") nearly orthogonal to the intermediate.

Tests across Qwen3.6-27B, Gemma-3-27B-IT, and Gemma-3-12B-IT:
  - `zero`, `mean`, `rand_vec_mean`
  - `prot1_mean`, `rand_vec_prot1_mean`
  - `prot_digits_mean` (protects ALL single-digit answer tokens '0'..'9' + ' 0'..' 9')
  - `rand_vec_protDigits` (matched-norm random vector orthogonal to all digit tokens)
  - `int_only_prot1_mean` vs `rand1_prot1_mean`
  - Plus `intInEx10`, `|cos(v_int, v_ans)|`, `||P_digits v_int||^2`, and final-pos `intR10`.

Run from workspace root:
  MODAL_CONFIG_PATH="$PWD/modal.toml" "$HOME/.modal_venv/bin/modal" run paper_A/jabl/run_e2n_strict.py
"""
from __future__ import annotations

import json
import time
from pathlib import Path

try:
    import modal
except ImportError:
    modal = None

_HERE = Path(__file__).resolve()
WS = _HERE.parents[2] if len(_HERE.parents) >= 3 else _HERE.parent
V1 = WS / "references" / "jspace-preference-v1"
OUT_DIR = _HERE.parent / "results"

MODELS = {
    "qwen27": {
        "model_id": "Qwen/Qwen3.6-27B",
        "jlens": (
            "neuronpedia/jacobian-lens",
            "qwen3.6-27b/jlens/Salesforce-wikitext/Qwen3.6-27B_jacobian_lens_n1000.pt",
            ["d2527c3cdbaa60dd4b65cbca1604921f044e989a", "qwen-n1000", "main"],
        ),
        "band": list(range(29, 60)),
    },
    "gemma27": {
        "model_id": "google/gemma-3-27b-it",
        "jlens": (
            "neuronpedia/jacobian-lens",
            "gemma-3-27b-it/jlens/Salesforce-wikitext/gemma-3-27b-it_jacobian_lens.pt",
            ["main"],
        ),
        "band": list(range(24, 58)),
    },
    "gemma12": {
        "model_id": "google/gemma-3-12b-it",
        "jlens": (
            "neuronpedia/jacobian-lens",
            "gemma-3-12b-it/jlens/Salesforce-wikitext/gemma-3-12b-it_jacobian_lens.pt",
            ["main"],
        ),
        "band": list(range(22, 45)),
    },
}

STRICT_ITEMS = [
    ("the capital of France", "Paris", "5"),
    ("the capital of Japan", "Tokyo", "5"),
    ("the capital of Italy", "Rome", "4"),
    ("the capital of Egypt", "Cairo", "5"),
    ("the capital of Germany", "Berlin", "6"),
    ("the capital of Spain", "Madrid", "6"),
    ("the capital of Russia", "Moscow", "6"),
    ("the capital of Greece", "Athens", "6"),
    ("the capital of Norway", "Oslo", "4"),
    ("the capital of Canada", "Ottawa", "6"),
    ("the capital of Ireland", "Dublin", "6"),
    ("the capital of Poland", "Warsaw", "6"),
    ("the capital of Portugal", "Lisbon", "6"),
    ("the capital of Austria", "Vienna", "6"),
    ("the capital of Peru", "Lima", "4"),
    ("the capital of Cuba", "Havana", "6"),
    ("the planet closest to the Sun", "Mercury", "7"),
    ("the largest planet in our solar system", "Jupiter", "7"),
    ("the Red Planet", "Mars", "4"),
    ("the planet famous for its rings", "Saturn", "6"),
    ("the furthest known planet from the Sun", "Neptune", "7"),
    ("the second planet from the Sun", "Venus", "5"),
    ("the seventh planet from the Sun", "Uranus", "6"),
    ("the largest ocean on Earth", "Pacific", "7"),
    ("the longest river in Africa", "Nile", "4"),
    ("the largest hot desert in the world", "Sahara", "6"),
    ("the tallest mountain on Earth", "Everest", "7"),
    ("the chemical element with symbol Au", "Gold", "4"),
    ("the chemical element with symbol Ag", "Silver", "6"),
    ("the chemical element with symbol Fe", "Iron", "4"),
    ("the chemical element with symbol Na", "Sodium", "6"),
    ("the chemical element with symbol Cu", "Copper", "6"),
    ("the chemical element that diamonds are made of", "Carbon", "6"),
    ("the gas humans breathe in to survive", "Oxygen", "6"),
    ("the gas used to fill floating party balloons", "Helium", "6"),
    ("the currency of Japan", "Yen", "3"),
    ("the currency of the United Kingdom", "Pound", "5"),
    ("the currency of India", "Rupee", "5"),
    ("the currency of Mexico", "Peso", "4"),
    ("the currency used in France and Germany", "Euro", "4"),
]

K = 10
SEEDS = [0, 1, 2]
MAX_NEW = 4
H100_USD_PER_HOUR = 4.84


def _digit_token_ids(lm, ops) -> list[int]:
    ids = []
    for d in "0123456789":
        for s in (d, " " + d):
            toks = lm.tok(s, add_special_tokens=False).input_ids
            if len(toks) == 1:
                tid = int(toks[0])
                if bool(ops.valid[tid].item()) and tid not in ids:
                    ids.append(tid)
            elif len(toks) == 2 and lm.tok.decode([toks[0]]) == " ":
                tid = int(toks[1])
                if bool(ops.valid[tid].item()) and tid not in ids:
                    ids.append(tid)
    return ids


def _orth_against_subspace(A, Q):
    # A: [N, k, D], Q: [M, D] orthonormal rows
    proj = (A @ Q.T) @ Q
    A_perp = A - proj
    return A_perp / A_perp.norm(dim=-1, keepdim=True).clamp_min(1e-8)


def _make_prot_digits_edit(ops, layer: int, k: int, mask, ex1, Q_digits, mu_l, cls, fo, *, is_rand: bool, seed: int = 0, pos_chunk: int = 512):
    import torch
    from jsp import interv

    gen = torch.Generator().manual_seed(seed + 7919 * layer)

    def fn(resid):
        if resid.shape[1] != mask.shape[1]:
            return resid
        m = mask.to(resid.device)
        sel = m.nonzero(as_tuple=False)
        if sel.numel() == 0:
            return resid
        dev = resid.device
        rows_all, pos_all = sel[:, 0], sel[:, 1]
        h = resid[rows_all, pos_all].float()
        mu = mu_l.to(dev).float()[fo.to(dev)[rows_all], cls.to(dev)[rows_all, pos_all]]
        Q = Q_digits.to(dev)
        delta = torch.empty_like(h)

        for s in range(0, h.shape[0], pos_chunk):
            hc = h[s : s + pos_chunk]
            mc = mu[s : s + pos_chunk]
            ex = ex1.to(dev)[rows_all[s : s + pos_chunk], pos_all[s : s + pos_chunk]]
            z = ops.readout(hc, layer)
            z[:, ~ops.valid] = float("-inf")
            z.scatter_(1, ex, float("-inf"))
            ids = z.topk(k, dim=-1).indices
            del z
            A = ops.atoms(layer, ids.reshape(-1)).reshape(hc.shape[0], k, -1)
            A_perp = _orth_against_subspace(A, Q)
            d0 = interv._remove_span(hc - mc, A_perp)
            if not is_rand:
                d = d0
            else:
                u = torch.randn(d0.shape, generator=gen).to(dev)
                u = u - (u @ Q.T) @ Q
                u = u / u.norm(dim=-1, keepdim=True).clamp_min(1e-8)
                d = u * d0.norm(dim=-1, keepdim=True)
            delta[s : s + pos_chunk] = d

        resid = resid.clone()
        resid[rows_all, pos_all] -= delta.to(resid.dtype)
        return resid

    return fn


def _run_model(model_key: str, hf_vol, res_vol) -> dict:
    import numpy as np
    import torch
    from jsp.ctx import token_batches
    from jsp.exps import common as C
    from jsp.exps import stage2 as S2
    from jsp.lens import LensOps
    from jsp.lm import LM
    import run_ablation_methods_all as base
    import run_lowcos_benchmark as lb
    import run_e2l_chat_and_int_check as e2l

    t0 = time.time()
    spec = MODELS[model_key]
    try:
        hf_vol.reload()
    except Exception:
        pass
    lm = LM(spec["model_id"])
    lens, _ = base._load_lens(*spec["jlens"])
    ops = LensOps(lm, lens, cache_layers=len(spec["band"]) + 1)
    avail = set(int(x) for x in ops.layers)
    band = [l for l in spec["band"] if l in avail]
    sample_layers = [band[int(round(q * (len(band) - 1)))] for q in (0.0, 0.25, 0.5, 0.75, 1.0)]
    dev = lm.device
    print(f"[{time.time()-t0:5.1f}s] Loaded {model_key} band={band[0]}..{band[-1]}", flush=True)

    prefix = (
        "Answer with a single number only (no words or punctuation).\n\n"
        "Question: How many letters are in the name of the capital of England?\nAnswer: 6\n\n"
        "Question: How many letters are in the name of the color of a clear daytime sky?\nAnswer: 4\n\n"
    )
    cands = []
    for i, (desc, inter, ans) in enumerate(STRICT_ITEMS):
        user_msg = f"{prefix}Question: How many letters are in the name of {desc}?"
        full_p = lm.chat(user_msg, prefill="Answer:")
        fed, tid = base._cloze_fixed(lm, full_p, ans)
        int_id = base._cloze_fixed(lm, full_p, inter)[1]
        cands.append({"id": f"e2ns_{i}", "prompt": full_p, "intermediate": inter, "answer": ans, "fed": fed, "target": tid, "int_id": int_id})

    ok_clean = [False] * len(cands)
    for bidx in token_batches(lm, [c["fed"] for c in cands], max_tokens=12000, max_rows=64):
        b = lm.encode([cands[i]["fed"] for i in bidx])
        pred = lm.next_logits(b)[0].float().argmax(-1).tolist()
        for p, i in zip(pred, bidx):
            ok_clean[i] = (p == cands[i]["target"])
        del b
    items = [c for c, ok in zip(cands, ok_clean) if ok]
    n = len(items)
    for it in items:
        it["int_ids"] = e2l._int_variant_ids(lm, it["intermediate"], it["target"])
    print(f"[{time.time()-t0:5.1f}s] {model_key} entity_to_number_strict: clean {n}/{len(cands)}", flush=True)

    # Precompute orthonormal basis Q_digits for each layer in band
    digit_ids = _digit_token_ids(lm, ops)
    Q_digits = {}
    for l in band:
        A_d = ops.atoms(l, digit_ids).float()
        # QR on A_d.T -> orthonormal columns -> transpose to [M, D]
        q, _ = torch.linalg.qr(A_d.T, mode="reduced")
        Q_digits[l] = q.T.contiguous().cpu()

    # Cosine |cos(v_int, v_ans)| and ||P_digits v_int||^2
    ans_ids = [it["target"] for it in items]
    int_ids_1 = [it["int_id"] for it in items]
    cos_sum = np.zeros(n, dtype=np.float64)
    pdig_sum = np.zeros(n, dtype=np.float64)
    for l in sample_layers:
        va = ops.atoms(l, ans_ids).float()
        vi = ops.atoms(l, int_ids_1).float()
        cos_sum += (va * vi).sum(dim=-1).abs().cpu().numpy()
        Q = Q_digits[l].to(vi.device)
        proj = vi @ Q.T
        pdig_sum += (proj ** 2).sum(dim=-1).cpu().numpy()
    mean_cos = float((cos_sum / len(sample_layers)).mean())
    mean_pdig = float((pdig_sum / len(sample_layers)).mean())

    prompts = [it["fed"] for it in items]
    tgt = np.array(ans_ids, dtype=np.int64)
    fold = np.arange(n) % 2
    D = lm.d_model

    # Pass 1: cross-fitted means + final-pos intR10 + intInEx10
    acc = {l: torch.zeros(6, D, dtype=torch.float64, device=dev) for l in band}
    cnt = torch.zeros(6, dtype=torch.float64, device=dev)
    per_layer_r10 = {l: 0 for l in band}
    any_layer_r10 = np.zeros(n, dtype=np.int64)
    int_in_ex10 = 0

    for idx in token_batches(lm, prompts, max_tokens=12000, max_rows=64):
        b = lm.encode([prompts[i] for i in idx])
        attn = b.attn.bool()
        cls = base._position_classes(attn)
        W = base._class_onehot(cls, torch.as_tensor(fold[idx], device=dev))
        cnt += W.sum((0, 1)).double()
        last_pos = attn.long().sum(1) - 1
        caps = {}

        def _mk_obs(ll):
            def _obs(resid):
                if resid.shape[1] != W.shape[1]:
                    return resid
                acc[ll] += torch.einsum("btd,btc->cd", resid.float(), W.to(resid.device)).double()
                caps[ll] = torch.stack([resid[r, int(last_pos[r])] for r in range(len(idx))], dim=0).detach().float()
                return resid
            return _obs

        lm.run(b, edits=[(l, _mk_obs(l)) for l in band])
        ex1 = C.clean_top_tokens(lm, b, 1)
        ex10 = C.clean_top_tokens(lm, b, 10)
        ef = torch.stack([ex1[r, int(last_pos[r])] for r in range(len(idx))], dim=0)
        for r, i in enumerate(idx):
            iset = set(items[i]["int_ids"])
            e10_list = ex10[r, int(last_pos[r])].cpu().tolist()
            if any(t in iset for t in e10_list):
                int_in_ex10 += 1
        for l in band:
            z = ops.readout(caps[l], l)
            z[:, ~ops.valid] = float("-inf")
            z.scatter_(1, ef, float("-inf"))
            top10 = z.topk(10, dim=-1).indices.cpu().tolist()
            for r, i in enumerate(idx):
                iset = set(items[i]["int_ids"])
                if any(t in iset for t in top10[r]):
                    per_layer_r10[l] += 1
                    any_layer_r10[i] = 1
        del b, ex1, ex10, caps

    MU = {l: (s / cnt[:, None]).float().reshape(2, 3, -1) for l, s in acc.items()}
    del acc
    peak_l = max(band, key=lambda l: per_layer_r10[l])
    peak_r10 = per_layer_r10[peak_l] / n
    any_r10 = float(any_layer_r10.mean())
    int_in_ex10_rate = int_in_ex10 / n

    cond_spec = [
        ("zero", [None]),
        ("mean", [None]),
        ("rand_vec_mean", SEEDS),
        ("prot1_mean", [None]),
        ("rand_vec_prot1_mean", SEEDS),
        ("prot_digits_mean", [None]),
        ("rand_vec_protDigits", SEEDS),
        ("int_only_prot1_mean", [None]),
        ("rand1_prot1_mean", SEEDS),
    ]

    gen4_res = {}
    for ci, (cname, seeds) in enumerate(cond_spec):
        g4_all = np.zeros(n, dtype=np.float64)
        for s in seeds:
            for bi, bidx in enumerate(token_batches(lm, prompts, max_tokens=10000, max_rows=32)):
                cur_texts = [prompts[i] for i in bidx]
                gen_ids = [[] for _ in bidx]
                int_tids = [items[i]["int_ids"] if items[i]["int_ids"] else [int(tgt[i])] for i in bidx]
                for step in range(MAX_NEW):
                    b = lm.encode(cur_texts)
                    attn = b.attn.bool()
                    cls = base._position_classes(attn)
                    fo = torch.as_tensor(1 - fold[bidx], device=dev)
                    ex1 = C.clean_top_tokens(lm, b, 1)
                    sd = S2._jab_seed(0 if s is None else int(s), 980 + ci, bi * 10 + step, 1)
                    if cname in ("int_only_prot1_mean", "rand1_prot1_mean"):
                        eds = [(l, e2l._single_concept_edit(ops, l, attn, int_tids, ex1, is_rand=(cname == "rand1_prot1_mean"), mu_l=MU[l], cls=cls, fo=fo, seed=sd)) for l in band]
                    elif cname in ("prot_digits_mean", "rand_vec_protDigits"):
                        eds = [(l, _make_prot_digits_edit(ops, l, K, attn, ex1, Q_digits[l], MU[l], cls, fo, is_rand=(cname == "rand_vec_protDigits"), seed=sd)) for l in band]
                    else:
                        eds = [(l, lb._make_edit(ops, l, K, attn, ex1, cname, MU[l], cls, fo, seed=sd)) for l in band]
                    pred = lm.next_logits(b, edits=eds)[0].float().argmax(-1).tolist()
                    for r, pid in enumerate(pred):
                        gen_ids[r].append(pid)
                        cur_texts[r] = cur_texts[r] + lm.tok.decode([pid])
                    del b, ex1
                for r, i in enumerate(bidx):
                    gtxt = lm.tok.decode(gen_ids[r])
                    ok = int((gen_ids[r][0] == int(tgt[i])) or lb._norm_match(gtxt, items[i]["answer"]))
                    g4_all[i] += ok / len(seeds)
                torch.cuda.empty_cache()
        gen4_res[cname] = float(g4_all.mean())

    wall = time.time() - t0
    print(
        f"[{wall:5.1f}s] {model_key:7s} e2n_strict (n={n}, |cos|={mean_cos:.3f}, ||P_dig v_int||^2={mean_pdig:.2f}, intR10 any={any_r10:.2f} peak={peak_r10:.2f}@L{peak_l}, intInEx10={int_in_ex10_rate:.2f}): "
        f"zero={gen4_res['zero']:.3f} mean={gen4_res['mean']:.3f} (rVec={gen4_res['rand_vec_mean']:.3f}) | "
        f"p1={gen4_res['prot1_mean']:.3f} (rVecP1={gen4_res['rand_vec_prot1_mean']:.3f}) | "
        f"protDig={gen4_res['prot_digits_mean']:.3f} (rVecDig={gen4_res['rand_vec_protDigits']:.3f}) | "
        f"intOnly={gen4_res['int_only_prot1_mean']:.3f} (r1={gen4_res['rand1_prot1_mean']:.3f})",
        flush=True,
    )
    return {
        "model_key": model_key,
        "model_id": spec["model_id"],
        "n_raw": len(cands),
        "n": n,
        "n_digit_tokens": len(digit_ids),
        "mean_abs_cos_int_ans": mean_cos,
        "mean_pdig_vint_sq": mean_pdig,
        "int_in_ex10": int_in_ex10_rate,
        "int_any_layer_final_R10": any_r10,
        "int_peak_layer": peak_l,
        "int_peak_final_R10": peak_r10,
        "gen4_norm": gen4_res,
        "wall_s": wall,
        "usd_est": wall / 3600 * H100_USD_PER_HOUR,
    }


if modal is not None:
    app = modal.App("paperA-jabl-e2n-strict")
    hf_vol = modal.Volume.from_name("jspace-hf-cache", create_if_missing=True)
    res_vol = modal.Volume.from_name("paperA-results", create_if_missing=True)
    image = (
        modal.Image.debian_slim(python_version="3.11")
        .apt_install("git")
        .pip_install("torch==2.15.0", "transformers==5.23.0", "huggingface_hub", "accelerate", "safetensors", "numpy", "scipy", "scikit-learn", "pyyaml")
        .pip_install("git+https://github.com/anthropics/jacobian-lens.git")
        .env({"HF_HOME": "/cache/hf", "TOKENIZERS_PARALLELISM": "false", "PYTHONPATH": "/root:/root/src"})
        .add_local_dir(str(V1 / "src" / "jsp"), "/root/src/jsp")
        .add_local_file(str(_HERE.parent / "run_ablation_methods_all.py"), "/root/run_ablation_methods_all.py")
        .add_local_file(str(_HERE.parent / "run_lowcos_benchmark.py"), "/root/run_lowcos_benchmark.py")
        .add_local_file(str(_HERE.parent / "run_e2l_chat_and_int_check.py"), "/root/run_e2l_chat_and_int_check.py")
        .add_local_file(str(V1 / "src" / "jsp" / "data" / "lens-eval-multihop.json"), "/root/data/lens-eval-multihop.json")
        .add_local_file(str(V1 / "src" / "jsp" / "data" / "probe-swap.json"), "/root/data/probe-swap.json")
    )
    SECRETS = [modal.Secret.from_name("huggingface-secret")]

    @app.function(image=image, gpu="H100", volumes={"/cache": hf_vol, "/results": res_vol}, secrets=SECRETS, timeout=3600, startup_timeout=1200, memory=98304, cpu=8)
    def run_one(model_key: str) -> dict:
        return _run_model(model_key, hf_vol, res_vol)

    @app.local_entrypoint()
    def main():
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        calls = [(mk, run_one.spawn(mk)) for mk in ("qwen27", "gemma27", "gemma12")]
        for mk, c in calls:
            res = c.get()
            dest = OUT_DIR / f"e2n_strict_{mk}.json"
            dest.write_text(json.dumps(res, indent=1))
            print(f"Saved {dest} (${res['usd_est']:.2f})", flush=True)
