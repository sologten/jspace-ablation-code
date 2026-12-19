"""Surgical diagnostic of Gemma-3-27B vs Qwen3.6-27B on Extractive QA (n=60).

Tests WHERE and WHY Gemma collapses to 0.0% (mean) / 3.3% (prot1_mean) on extractive QA:
  1. Position split under `mean` and `prot1_mean`:
     - `all_pos`              : standard all-position ablation
     - `final_pos_only`       : ablate ONLY the final answer-readout position
     - `prefix_only`          : ablate ONLY non-final positions (passage + question)
     - `prot_global_ans_mean` : ablate all positions, protecting the final gold answer token
                                at EVERY position (not just clean top-1 at each pos)
  2. Readout diagnostic: how often is the target answer token `v_q` in top-10 J-lens readout
     at (a) the passage position where `v_q` occurs, and (b) the final position?
  3. Failure mode analysis: when Gemma fails, does it predict another entity from the passage
     (`distractor`), punctuation/whitespace, or an unrelated word?

Run from workspace root:
  MODAL_CONFIG_PATH="$PWD/modal.toml" "$HOME/.modal_venv/bin/modal" run paper_A/jabl/diag_gemma_extractive.py
"""
from __future__ import annotations

import json
import random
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
H100_USD_PER_HOUR = 4.84


def _build_extractive() -> list[dict]:
    rng = random.Random(42)
    ext_prefix = (
        "Answer the question with a single word from the passage.\n\n"
        "Passage: Claire works in Boston, Derek works in Vienna, and Elena works in Seoul.\n"
        "Question: What city does Derek work in?\nAnswer: Vienna\n\n"
        "Passage: Victor owns a falcon, Wendy owns a rabbit, and Xavier owns a turtle.\n"
        "Question: What animal does Victor own?\nAnswer: falcon\n\n"
    )
    names = ["Alice", "Bob", "Carol", "David", "Emma", "Frank", "Grace", "Henry", "Iris", "Jack", "Kate", "Leo", "Maya", "Noah", "Owen", "Paul", "Rose", "Sam"]
    cities = ["Paris", "Tokyo", "Rome", "Cairo", "Lima", "Oslo", "Madrid", "Berlin", "London", "Austin", "Dublin", "Lisbon", "Athens", "Prague"]
    colors = ["red", "blue", "green", "yellow", "purple", "orange", "black", "white", "silver", "golden"]
    animals = ["dog", "cat", "fox", "wolf", "bear", "lion", "tiger", "eagle", "shark", "whale", "horse", "deer"]
    fruits = ["apple", "mango", "peach", "grape", "lemon", "melon", "plum", "pear", "cherry", "olive"]
    ext_templates = [
        (cities, "Passage: {n1} lives in {v1}, {n2} lives in {v2}, and {n3} lives in {v3}.\nQuestion: What city does {nq} live in?\nAnswer:"),
        (colors, "Passage: {n1} chose {v1}, {n2} chose {v2}, and {n3} chose {v3}.\nQuestion: What color did {nq} choose?\nAnswer:"),
        (animals, "Passage: {n1} owns a {v1}, {n2} owns a {v2}, and {n3} owns a {v3}.\nQuestion: What animal does {nq} own?\nAnswer:"),
        (fruits, "Passage: {n1} likes {v1}, {n2} likes {v2}, and {n3} likes {v3}.\nQuestion: What fruit does {nq} like?\nAnswer:"),
    ]
    out = []
    for i in range(60):
        vals, tmpl = ext_templates[i % len(ext_templates)]
        n1, n2, n3 = rng.sample(names, 3)
        v1, v2, v3 = rng.sample(vals, 3)
        q_idx = i % 3
        nq, vq = [n1, n2, n3][q_idx], [v1, v2, v3][q_idx]
        distractors = [v for v in (v1, v2, v3) if v != vq]
        out.append({
            "id": f"ext_{i}",
            "prompt": ext_prefix + tmpl.format(n1=n1, n2=n2, n3=n3, v1=v1, v2=v2, v3=v3, nq=nq),
            "answer": vq,
            "distractors": distractors,
        })
    return out


def _cloze_fixed(lm, prompt: str, answer: str) -> tuple[str, int]:
    fed = prompt.rstrip()
    lead = " " if (fed != prompt or (fed and fed[-1].isalnum()) or (fed and fed[-1] in ":=")) else ""
    ids = lm.tok(lead + answer, add_special_tokens=False).input_ids
    if lead == " " and len(ids) >= 2 and lm.tok.decode([ids[0]]) == " ":
        fed_fixed = prompt if prompt.endswith(" ") else prompt + " "
        raw_ids = lm.tok(answer, add_special_tokens=False).input_ids
        return fed_fixed, int(raw_ids[0])
    return fed, int(ids[0])


def _position_classes(attn):
    import torch

    attn = attn.bool()
    B, T = attn.shape
    lengths = attn.long().sum(1)
    ar = torch.arange(T, device=attn.device)[None, :].expand(B, T)
    cls = torch.ones(B, T, dtype=torch.long, device=attn.device)
    cls[ar == (lengths - 1)[:, None]] = 2
    cls[:, 0] = 0
    cls[~attn] = -1
    return cls


def _class_onehot(cls, fold_rows):
    import torch

    B, T = cls.shape
    real = cls >= 0
    col = fold_rows.to(cls.device).long()[:, None].expand(B, T) * 3 + cls.clamp_min(0)
    W = torch.zeros(B, T, 6, dtype=torch.float32, device=cls.device)
    W.scatter_(2, col[..., None], real[..., None].float())
    return W


def _orth_against(A, E):
    import torch

    if E.shape[1] == 1:
        dots = (A * E).sum(dim=-1, keepdim=True)
        A_perp = A - dots * E
    else:
        G = E @ E.transpose(1, 2)
        eye = torch.eye(G.shape[-1], device=G.device, dtype=G.dtype)
        coef = torch.linalg.solve(G + 1e-6 * eye, E @ A.transpose(1, 2))
        A_perp = A - coef.transpose(1, 2) @ E
    norms = A_perp.norm(dim=-1, keepdim=True)
    return torch.where(norms > 1e-5, A_perp / norms.clamp_min(1e-5), torch.zeros_like(A_perp))


def _load_lens(repo: str, filename: str, revisions: list[str]):
    import jlens
    import torch
    from huggingface_hub import hf_hub_download

    last_err = None
    for rev in revisions:
        for local_only in (True, False):
            try:
                path = hf_hub_download(repo, filename, revision=rev, local_files_only=local_only)
                try:
                    return jlens.JacobianLens.load(path), rev
                except Exception:
                    pass
                ck = torch.load(path, map_location="cpu", weights_only=False)
                if isinstance(ck, dict) and ("J" in ck or "jacobians" in ck):
                    J = {int(k): v for k, v in (ck["J"] if "J" in ck else ck["jacobians"]).items()}
                    d = next(iter(J.values())).shape[0]
                    return jlens.JacobianLens(J, n_prompts=int(ck.get("n_prompts", 0)), d_model=int(ck.get("d_model", d))), rev
            except Exception as e:
                last_err = e
    raise RuntimeError(f"Could not load lens: {last_err}")


def _make_edit(ops, layer: int, k: int, mask, ex_ids, prot: bool, mu_l, cls, fo, *, pos_chunk: int = 512):
    import torch
    from jsp import interv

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
        delta = torch.empty_like(h)
        for s in range(0, h.shape[0], pos_chunk):
            hc = h[s : s + pos_chunk]
            mc = mu[s : s + pos_chunk]
            ex = ex_ids.to(dev)[rows_all[s : s + pos_chunk], pos_all[s : s + pos_chunk]]  # [n, e]
            z = ops.readout(hc, layer)
            z[:, ~ops.valid] = float("-inf")
            z.scatter_(1, ex, float("-inf"))
            ids = z.topk(k, dim=-1).indices
            del z
            A = ops.atoms(layer, ids.reshape(-1)).reshape(hc.shape[0], k, -1)
            if prot:
                E = ops.atoms(layer, ex.reshape(-1)).reshape(hc.shape[0], ex.shape[1], -1)
                A = _orth_against(A, E)
            delta[s : s + pos_chunk] = interv._remove_span(hc - mc, A)
        resid = resid.clone()
        resid[rows_all, pos_all] -= delta.to(resid.dtype)
        return resid

    return fn


def _run_model(model_key: str, hf_vol, res_vol) -> dict:
    import numpy as np
    import torch
    from jsp.ctx import token_batches
    from jsp.exps import common as C
    from jsp.lens import LensOps
    from jsp.lm import LM

    t0 = time.time()
    spec = MODELS[model_key]
    try:
        hf_vol.reload()
    except Exception:
        pass
    lm = LM(spec["model_id"])
    lens, _ = _load_lens(*spec["jlens"])
    ops = LensOps(lm, lens, cache_layers=len(spec["band"]) + 1)
    avail = set(int(x) for x in ops.layers)
    band = [l for l in spec["band"] if l in avail]
    mid_layer = band[len(band) // 2]
    dev = lm.device
    print(f"[{time.time()-t0:6.1f}s] Loaded {model_key} band={band[0]}..{band[-1]}", flush=True)

    raw_items = _build_extractive()
    items = []
    for it in raw_items:
        head, sep, tail = it["prompt"].rpartition("\n")
        full_p = lm.chat(head, prefill=tail)
        fed, tid = _cloze_fixed(lm, full_p, it["answer"])
        dist_tids = [_cloze_fixed(lm, full_p, d)[1] for d in it["distractors"]]
        items.append({**it, "fed": fed, "target": tid, "dist_tids": dist_tids})

    prompts = [x["fed"] for x in items]
    tgt = np.array([x["target"] for x in items], dtype=np.int64)
    n = len(items)
    fold = np.arange(n) % 2
    D = lm.d_model

    # Pass 1: cross-fitted means + check if target token `v_q` is in top-10 at passage occurrence & final pos
    acc = {l: torch.zeros(6, D, dtype=torch.float64, device=dev) for l in band}
    cnt = torch.zeros(6, dtype=torch.float64, device=dev)
    mid_r10_passage = []
    mid_r10_final = []

    for idx in token_batches(lm, prompts, max_tokens=12000, max_rows=64):
        b = lm.encode([prompts[i] for i in idx])
        attn = b.attn.bool()
        cls = _position_classes(attn)
        W = _class_onehot(cls, torch.as_tensor(fold[idx], device=dev))
        cnt += W.sum((0, 1)).double()
        cap = {}

        def _mk_obs(ll):
            def _obs(resid):
                if resid.shape[1] != W.shape[1]:
                    return resid
                acc[ll] += torch.einsum("btd,btc->cd", resid.float(), W.to(resid.device)).double()
                if ll == mid_layer:
                    cap["h"] = resid.detach().float()
                return resid
            return _obs

        lm.run(b, edits=[(l, _mk_obs(l)) for l in band])
        # Check mid_layer top-10 readout at passage token occurrence & final position
        last_pos = attn.long().sum(1) - 1
        for r, i in enumerate(idx):
            tid = int(tgt[i])
            row_ids = b.ids[r, : int(last_pos[r]) + 1].tolist()
            # Find last occurrence of target token in the prompt (the passage occurrence)
            occ = [p for p, tok_id in enumerate(row_ids) if tok_id == tid]
            if occ:
                p_occ = occ[-1]
                z_p = ops.readout(cap["h"][r, p_occ : p_occ + 1], mid_layer)[0]
                z_p[~ops.valid] = float("-inf")
                top10_p = z_p.topk(10).indices.tolist()
                mid_r10_passage.append(int(tid in top10_p))
            z_f = ops.readout(cap["h"][r, int(last_pos[r]) : int(last_pos[r]) + 1], mid_layer)[0]
            z_f[~ops.valid] = float("-inf")
            top10_f = z_f.topk(10).indices.tolist()
            mid_r10_final.append(int(tid in top10_f))
        del b, cap

    MU = {l: (s / cnt[:, None]).float().reshape(2, 3, -1) for l, s in acc.items()}
    del acc

    conds = [
        "clean",
        "all_pos_mean",
        "all_pos_prot1_mean",
        "final_pos_only_mean",
        "final_pos_only_prot1_mean",
        "prefix_only_mean",
        "prefix_only_prot1_mean",
        "all_pos_prot_global_ans_mean",
    ]
    preds = {c: [None] * n for c in conds}

    for bi, bidx in enumerate(token_batches(lm, prompts, max_tokens=12000, max_rows=64)):
        b = lm.encode([prompts[i] for i in bidx])
        attn = b.attn.bool()
        cls = _position_classes(attn)
        fo = torch.as_tensor(1 - fold[bidx], device=dev)
        ex1 = C.clean_top_tokens(lm, b, 1)  # [B, T, 1]
        # Global answer protection: protect BOTH ex1[r,t] AND the final gold answer token tgt[i] at EVERY position!
        tgt_b = torch.tensor([int(tgt[i]) for i in bidx], dtype=torch.long, device=dev)[:, None, None].expand(len(bidx), attn.shape[1], 1)
        ex_global = torch.cat([ex1.to(dev), tgt_b], dim=-1)  # [B, T, 2]

        mask_all = attn
        mask_final = (cls == 2)
        mask_prefix = attn & (cls != 2)

        def run_c(cname, mask, ex_t, prot):
            if cname == "clean":
                lg = lm.next_logits(b)[0].float()
            else:
                eds = [(l, _make_edit(ops, l, K, mask, ex_t, prot, MU[l], cls, fo)) for l in band]
                lg = lm.next_logits(b, edits=eds)[0].float()
            pr = lg.argmax(-1).tolist()
            for r, i in enumerate(bidx):
                preds[cname][i] = pr[r]

        run_c("clean", mask_all, ex1, False)
        run_c("all_pos_mean", mask_all, ex1, False)
        run_c("all_pos_prot1_mean", mask_all, ex1, True)
        run_c("final_pos_only_mean", mask_final, ex1, False)
        run_c("final_pos_only_prot1_mean", mask_final, ex1, True)
        run_c("prefix_only_mean", mask_prefix, ex1, False)
        run_c("prefix_only_prot1_mean", mask_prefix, ex1, True)
        run_c("all_pos_prot_global_ans_mean", mask_all, ex_global, True)

        del b, ex1, ex_global
        torch.cuda.empty_cache()

    summary = {}
    for c in conds:
        acc_val = sum(int(preds[c][i] == int(tgt[i])) for i in range(n)) / n
        dist_val = sum(int(preds[c][i] in items[i]["dist_tids"]) for i in range(n) if preds[c][i] != int(tgt[i]))
        n_fail = sum(int(preds[c][i] != int(tgt[i])) for i in range(n))
        sample_fails = [
            (items[i]["answer"], lm.tok.decode([preds[c][i]]))
            for i in range(n) if preds[c][i] != int(tgt[i])
        ][:6]
        summary[c] = {
            "acc": acc_val,
            "n_fail": n_fail,
            "fail_is_distractor_rate": (dist_val / n_fail) if n_fail else 0.0,
            "sample_fails": sample_fails,
        }
        print(
            f"  {model_key} {c:30s}: acc={acc_val:.3f} (fail={n_fail:2d}, distractor={summary[c]['fail_is_distractor_rate']:.2f}) fails={sample_fails[:4]}",
            flush=True,
        )

    wall = time.time() - t0
    out = {
        "model_key": model_key,
        "model_id": spec["model_id"],
        "band": band,
        "mid_layer": mid_layer,
        "mid_r10_at_passage_occ": float(np.mean(mid_r10_passage)) if mid_r10_passage else None,
        "mid_r10_at_final_pos": float(np.mean(mid_r10_final)) if mid_r10_final else None,
        "summary": summary,
        "wall_s": wall,
        "usd_est": wall / 3600 * H100_USD_PER_HOUR,
    }
    print(
        f"[{wall:5.1f}s] {model_key} mid-layer R@10 of answer: at_passage_occ={out['mid_r10_at_passage_occ']:.3f}, at_final={out['mid_r10_at_final_pos']:.3f} (${out['usd_est']:.2f})",
        flush=True,
    )
    return out


if modal is not None:
    app = modal.App("paperA-jabl-diag-extractive")
    hf_vol = modal.Volume.from_name("jspace-hf-cache", create_if_missing=True)
    res_vol = modal.Volume.from_name("paperA-results", create_if_missing=True)
    image = (
        modal.Image.debian_slim(python_version="3.11")
        .apt_install("git")
        .pip_install("torch==2.15.0", "transformers==5.23.0", "huggingface_hub", "accelerate", "safetensors", "numpy", "scipy", "scikit-learn", "pyyaml")
        .pip_install("git+https://github.com/anthropics/jacobian-lens.git")
        .env({"HF_HOME": "/cache/hf", "TOKENIZERS_PARALLELISM": "false", "PYTHONPATH": "/root/src"})
        .add_local_dir(str(V1 / "src" / "jsp"), "/root/src/jsp")
    )
    SECRETS = [modal.Secret.from_name("huggingface-secret")]

    @app.function(image=image, gpu="H100", volumes={"/cache": hf_vol, "/results": res_vol}, secrets=SECRETS, timeout=1800, startup_timeout=1200, memory=98304, cpu=8)
    def run_one(model_key: str) -> dict:
        return _run_model(model_key, hf_vol, res_vol)

    @app.local_entrypoint()
    def main():
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        calls = [(mk, run_one.spawn(mk)) for mk in ("gemma27", "qwen27")]
        for mk, c in calls:
            res = c.get()
            dest = OUT_DIR / f"diag_extractive_{mk}.json"
            dest.write_text(json.dumps(res, indent=1))
            print(f"Saved {dest}", flush=True)
