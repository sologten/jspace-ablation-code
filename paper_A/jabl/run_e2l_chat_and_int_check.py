"""Run `entity_to_letter` (chat format) on Gemma-3-27B, Gemma-3-12B, and Qwen3.6-27B,
AND test the empirical 'un-shortcuttable intermediate' diagnostic comparing
`entity_to_letter` vs `entity_to_number`:
  1. Final-position intermediate Recall@10 (any-layer & peak-layer across the band)
  2. Surgical 1-concept `int_only_prot1_mean` ablation vs `rand1_prot1_mean` (3 seeds)
  3. Broad `zero`, `mean`, `rand_vec_mean`, `prot1_mean`, `rand_vec_prot1_mean` (gen4_norm)

Run from workspace root:
  MODAL_CONFIG_PATH="$PWD/modal.toml" "$HOME/.modal_venv/bin/modal" run paper_A/jabl/run_e2l_chat_and_int_check.py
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
    "qwen27": {
        "model_id": "Qwen/Qwen3.6-27B",
        "jlens": (
            "neuronpedia/jacobian-lens",
            "qwen3.6-27b/jlens/Salesforce-wikitext/Qwen3.6-27B_jacobian_lens_n1000.pt",
            ["d2527c3cdbaa60dd4b65cbca1604921f044e989a", "qwen-n1000", "main"],
        ),
        "band": list(range(29, 60)),
    },
}

K = 10
SEEDS = [0, 1, 2]
MAX_NEW = 4
H100_USD_PER_HOUR = 4.84


def _int_variant_ids(lm, word: str, exclude_id: int) -> list[int]:
    if not word:
        return []
    w = str(word).strip()
    forms = []
    for base_w in (w, w.lower(), w.capitalize(), w.upper()):
        for v in (" " + base_w, base_w):
            if v not in forms:
                forms.append(v)
    out = []
    for v in forms:
        ids = lm.tok(v, add_special_tokens=False).input_ids
        if len(ids) == 1 and int(ids[0]) != exclude_id and int(ids[0]) not in out:
            out.append(int(ids[0]))
        elif len(ids) == 2 and lm.tok.decode([ids[0]]) == " " and int(ids[1]) != exclude_id and int(ids[1]) not in out:
            out.append(int(ids[1]))
    if not out:
        ids = lm.tok(" " + w, add_special_tokens=False).input_ids
        tid = int(ids[1]) if (len(ids) >= 2 and lm.tok.decode([ids[0]]) == " ") else int(ids[0])
        if tid != exclude_id:
            out.append(tid)
    return out


def _single_concept_edit(ops, layer: int, mask, row_token_ids: list[list[int]], ex1, *, is_rand: bool, mu_l, cls, fo, seed: int = 0):
    import torch
    from jsp import interv
    import run_ablation_methods_all as base

    gen = torch.Generator().manual_seed(seed + 7919 * layer)
    valid_ids = ops.valid.nonzero(as_tuple=False).squeeze(-1)
    B = len(row_token_ids)
    max_m = max(len(x) for x in row_token_ids)
    padded = torch.tensor([x + [x[0]] * (max_m - len(x)) for x in row_token_ids], dtype=torch.long)

    def fn(resid):
        if resid.shape[1] != mask.shape[1]:
            return resid
        m = mask.to(resid.device)
        sel = m.nonzero(as_tuple=False)
        if sel.numel() == 0:
            return resid
        dev = resid.device
        rows, pos = sel[:, 0], sel[:, 1]
        h = resid[rows, pos].float()
        mu = mu_l.to(dev).float()[fo.to(dev)[rows], cls.to(dev)[rows, pos]]
        v_dev = valid_ids.to(dev)
        if is_rand:
            r_idx = torch.randint(0, v_dev.shape[0], (B, max_m), generator=gen).to(dev)
            rids = v_dev[r_idx]
        else:
            rids = padded.to(dev)
        A = ops.atoms(layer, rids.reshape(-1)).reshape(B, max_m, -1)[rows]
        ex = ex1.to(dev)[rows, pos]
        E = ops.atoms(layer, ex.reshape(-1)).reshape(h.shape[0], 1, -1)
        A_perp = base._orth_against_single(A, E)
        d = interv._remove_span(h - mu, A_perp)
        resid = resid.clone()
        resid[rows, pos] -= d.to(resid.dtype)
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

    raw_tasks = lb._build_lowcos_tasks()
    # Build chat-formatted entity_to_letter and raw-cloze entity_to_number
    e2l_prefix = (
        "Answer with a single capital letter only (no quotes or punctuation).\n\n"
        "Question: What letter does the capital of England start with?\nAnswer: L\n\n"
        "Question: What letter does the largest mammal on Earth start with?\nAnswer: B\n\n"
    )
    e2l_chat = []
    for it in raw_tasks["entity_to_letter"]:
        # Convert "Fact: The capital of France starts with the letter" -> chat Q&A
        q_body = it["prompt"].replace("Fact: ", "").replace(" starts with the letter", "")
        user_msg = f"{e2l_prefix}Question: What letter does {q_body[0].lower() + q_body[1:]} start with?"
        full_p = lm.chat(user_msg, prefill="Answer:")
        e2l_chat.append({**it, "prompt": full_p})

    tasks = {
        "entity_to_letter_chat": e2l_chat,
        "entity_to_number": raw_tasks["entity_to_number"],
    }

    cond_spec = [
        ("zero", [None]),
        ("mean", [None]),
        ("rand_vec_mean", SEEDS),
        ("prot1_mean", [None]),
        ("rand_vec_prot1_mean", SEEDS),
        ("int_only_prot1_mean", [None]),
        ("rand1_prot1_mean", SEEDS),
    ]

    results = {}
    for ti, (tname, raw_items) in enumerate(tasks.items()):
        cands = []
        for it in raw_items:
            fed, tid = base._cloze_fixed(lm, it["prompt"], it["answer"])
            int_id = base._cloze_fixed(lm, it["prompt"], it["intermediate"])[1]
            cands.append({**it, "fed": fed, "target": tid, "int_id": int_id})

        ok_clean = [False] * len(cands)
        for bidx in token_batches(lm, [c["fed"] for c in cands], max_tokens=12000, max_rows=64):
            b = lm.encode([cands[i]["fed"] for i in bidx])
            pred = lm.next_logits(b)[0].float().argmax(-1).tolist()
            for p, i in zip(pred, bidx):
                ok_clean[i] = (p == cands[i]["target"])
            del b
        items = [c for c, ok in zip(cands, ok_clean) if ok]
        n = len(items)
        print(f"[{time.time()-t0:5.1f}s] {model_key} {tname}: clean {n}/{len(cands)}", flush=True)
        if n < 10:
            results[tname] = {"n_raw": len(cands), "n": n, "skipped": True}
            continue

        for it in items:
            it["int_ids"] = _int_variant_ids(lm, it["intermediate"], it["target"])

        # Cosine |cos(v_int, v_ans)|
        ans_ids = [it["target"] for it in items]
        int_ids_1 = [it["int_id"] for it in items]
        cos_sum = np.zeros(n, dtype=np.float64)
        for l in sample_layers:
            va = ops.atoms(l, ans_ids).float()
            vi = ops.atoms(l, int_ids_1).float()
            cos_sum += (va * vi).sum(dim=-1).abs().cpu().numpy()
        mean_cos = float((cos_sum / len(sample_layers)).mean())

        prompts = [it["fed"] for it in items]
        tgt = np.array(ans_ids, dtype=np.int64)
        fold = np.arange(n) % 2
        D = lm.d_model

        # Pass 1: cross-fitted means + per-layer final-pos intermediate Recall@10
        acc = {l: torch.zeros(6, D, dtype=torch.float64, device=dev) for l in band}
        cnt = torch.zeros(6, dtype=torch.float64, device=dev)
        per_layer_r10 = {l: 0 for l in band}
        any_layer_r10 = np.zeros(n, dtype=np.int64)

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
            ef = torch.stack([ex1[r, int(last_pos[r])] for r in range(len(idx))], dim=0)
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
            del b, ex1, caps

        MU = {l: (s / cnt[:, None]).float().reshape(2, 3, -1) for l, s in acc.items()}
        del acc
        peak_l = max(band, key=lambda l: per_layer_r10[l])
        peak_r10 = per_layer_r10[peak_l] / n
        any_r10 = float(any_layer_r10.mean())

        # Pass 2: evaluate all conditions with gen4_norm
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
                        sd = S2._jab_seed(0 if s is None else int(s), 800 + ti * 20 + ci, bi * 10 + step, 1)
                        if cname in ("int_only_prot1_mean", "rand1_prot1_mean"):
                            eds = [(l, _single_concept_edit(ops, l, attn, int_tids, ex1, is_rand=(cname == "rand1_prot1_mean"), mu_l=MU[l], cls=cls, fo=fo, seed=sd)) for l in band]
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

        results[tname] = {
            "n_raw": len(cands),
            "n": n,
            "mean_abs_cos_int_ans": mean_cos,
            "int_any_layer_final_R10": any_r10,
            "int_peak_layer": peak_l,
            "int_peak_final_R10": peak_r10,
            "gen4_norm": gen4_res,
        }
        print(
            f"[{time.time()-t0:5.1f}s] {model_key:7s} {tname:21s} (n={n:2d}, |cos|={mean_cos:.3f}, intR10 any={any_r10:.2f} peak={peak_r10:.2f}@L{peak_l}): "
            f"zero={gen4_res['zero']:.3f} mean={gen4_res['mean']:.3f} (rVec={gen4_res['rand_vec_mean']:.3f}) | "
            f"p1Mu={gen4_res['prot1_mean']:.3f} (rVecP1={gen4_res['rand_vec_prot1_mean']:.3f}) | "
            f"intOnly={gen4_res['int_only_prot1_mean']:.3f} (r1={gen4_res['rand1_prot1_mean']:.3f})",
            flush=True,
        )
        del MU
        torch.cuda.empty_cache()

    wall = time.time() - t0
    return {"model_key": model_key, "model_id": spec["model_id"], "results": results, "wall_s": wall, "usd_est": wall / 3600 * H100_USD_PER_HOUR}


if modal is not None:
    app = modal.App("paperA-jabl-e2l-chat-intcheck")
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
        calls = [(mk, run_one.spawn(mk)) for mk in ("gemma27", "gemma12", "qwen27")]
        for mk, c in calls:
            res = c.get()
            dest = OUT_DIR / f"e2l_chat_intcheck_{mk}.json"
            dest.write_text(json.dumps(res, indent=1))
            print(f"Saved {dest} (${res['usd_est']:.2f})", flush=True)
