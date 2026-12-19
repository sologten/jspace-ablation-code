"""lw600 Run 62c. TRUE Clamped Lens-Coordinate Swap (fixing the involution oscillation bug of applying
unclamped lens_swap at consecutive layers!).

True clamped swap (Gurnee et al. Fig 13 / Fig 18):
  1. Clean pass: record clean lens coordinates c_clean[l] = V_l^+ h_clean[l] at every layer l in band.
  2. Patched pass: at every layer l in band, clamp lens coordinates to
       c_target[l] = c_clean[l] + alpha * (sigma(c_clean[l]) - c_clean[l])
     via
       h_patched[l] = h[l] + V_l (c_target[l] - V_l^+ h[l]).
  This holds the swapped coordinates steady across all layers without T_1^2 = I oscillation or
  (-3)^L blowup at alpha=2.

Tests BOTH:
  (A) Factual 2-hop positive controls (Einstein Germany->France, Curie Poland->Japan)
  (B) Run 21 stories (d2 & d3, 120 items) across q, all, link2_tok, link2_sent, link3_both, ans, LL & RND controls.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import modal

_HERE = Path(__file__).resolve()
WS = _HERE.parents[2] if len(_HERE.parents) >= 3 else _HERE.parent
V1 = WS / "references" / "jspace-preference-v1"
CODE = "/root/lw600_code"
ITEMS_REL = "experiments/lw600/data/run21_items_v1.json"

app = modal.App("lw600-r62c-clamped")
hf_vol = modal.Volume.from_name("jspace-hf-cache", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git")
    .pip_install(
        "torch==2.15.0",
        "transformers==5.23.0",
        "huggingface_hub",
        "accelerate",
        "safetensors",
        "numpy",
        "scipy",
        "scikit-learn",
        "pyyaml",
    )
    .pip_install("git+https://github.com/anthropics/jacobian-lens.git")
    .env({"HF_HOME": "/cache/hf", "TOKENIZERS_PARALLELISM": "false", "PYTHONPATH": "/root/src"})
    .add_local_dir(str(V1 / "src" / "jsp"), "/root/src/jsp")
    .add_local_file(str(_HERE.parent / "lesion_formats.py"), f"{CODE}/lesion_formats.py")
    .add_local_file(str(_HERE.parent / "run19_ll_operator.py"), f"{CODE}/run19_ll_operator.py")
    .add_local_file(str(_HERE.parent / "run62_r21_swap.py"), f"{CODE}/run62_r21_swap.py")
    .add_local_file(str(WS / ITEMS_REL), "/root/lw600_items/run21_items_v1.json")
)
SECRETS = [modal.Secret.from_name("huggingface-secret")]

CONDS = [
    ("clean", "clean", "mid2", None, [], 0.0),
    # True clamped swaps on Run 21: q, all, link2_tok, link2_sent, link3_both, ans
    ("J|mid2|q|24-59|a1", "J", "mid2", "q", list(range(24, 60)), 1.0),
    ("J|mid2|q|24-59|a2", "J", "mid2", "q", list(range(24, 60)), 2.0),
    ("J|mid2|all|24-59|a1", "J", "mid2", "all", list(range(24, 60)), 1.0),
    ("J|mid2|link2_tok|24-59|a1", "J", "mid2", "link2_tok", list(range(24, 60)), 1.0),
    ("J|mid2|link2_tok|16-59|a1", "J", "mid2", "link2_tok", list(range(16, 60)), 1.0),
    ("J|mid2|link2_tok|24-59|a2", "J", "mid2", "link2_tok", list(range(24, 60)), 2.0),
    ("J|mid2|link2_sent|24-59|a1", "J", "mid2", "link2_sent", list(range(24, 60)), 1.0),
    ("J|mid2|link2_sent|16-59|a1", "J", "mid2", "link2_sent", list(range(16, 60)), 1.0),
    ("J|mid2|link3_both|24-59|a1", "J", "mid2", "link3_both", list(range(24, 60)), 1.0),
    ("J|mid2|link3_both|16-59|a1", "J", "mid2", "link3_both", list(range(16, 60)), 1.0),
    # Controls on link2_tok 16-59 & link3_both 16-59
    ("LL|mid2|link2_tok|16-59|a1", "LL", "mid2", "link2_tok", list(range(16, 60)), 1.0),
    ("RND|mid2|link2_tok|16-59|a1", "RND", "mid2", "link2_tok", list(range(16, 60)), 1.0),
    # Answer swap with true clamping
    ("J|ans|q|24-59|a1", "J", "ans", "q", list(range(24, 60)), 1.0),
]


def pinv_proj(V):
    """V: [M, K, D] float32 -> P = (V V^T)^+ V: [M, K, D] float32."""
    import torch
    G = torch.bmm(V, V.transpose(1, 2))
    return torch.bmm(torch.linalg.pinv(G), V)


@app.function(
    image=image, gpu="H100", volumes={"/cache": hf_vol}, secrets=SECRETS,
    timeout=480, startup_timeout=1200, memory=98304, cpu=8, scaledown_window=2,
)
def run_clamped() -> dict:
    import numpy as np
    import torch
    from jsp.ctx import token_batches
    from jsp.lens import LensOps
    from jsp.lm import LM, Batch

    sys.path.insert(0, CODE)
    real = sys.modules.get("modal")
    sys.modules["modal"] = None
    try:
        import lesion_formats as R2
        import run19_ll_operator as LLOP
        import run62_r21_swap as R62
    finally:
        if real is not None:
            sys.modules["modal"] = real
        else:
            sys.modules.pop("modal", None)

    torch.set_grad_enabled(False)
    t0 = time.time()
    spec = R2.MODELS["qwen27"]
    lm = LM(spec["model_id"])
    lens, rev = R2._load_lens(*spec["jlens"])
    all_layers = list(range(16, 60))
    ops = LensOps(lm, lens, cache_layers=len(all_layers) + 2)
    tok = lm.tok
    dev, D = lm.device, lm.d_model
    pad_id = int(tok.pad_token_id)
    AB = {"A": R2._single_ids(lm, ["A", " A"]), "B": R2._single_ids(lm, ["B", " B"])}
    print(f"Loaded in {time.time()-t0:.1f}s", flush=True)

    # ------------------------------------------------------------------
    # (A) Positive control verification: TRUE clamped swap on Einstein & Curie
    # ------------------------------------------------------------------
    pos_out = []
    for name, raw_p, src, tgt in (
        ("einstein_germany_france", "What is the capital of the country where Albert Einstein was born? Answer with one word.", "Germany", "France"),
        ("curie_poland_japan", "What is the capital of the country where Marie Curie was born? Answer with one word.", "Poland", "Japan"),
    ):
        b = lm.encode([lm.chat(raw_p)])
        s_id = tok(" " + src, add_special_tokens=False).input_ids[0]
        t_id = tok(" " + tgt, add_special_tokens=False).input_ids[0]
        ws = list(range(24, 60))
        cap = lm.run(b, capture=ws).acts
        lg_clean, _ = lm.next_logits(b)
        res_p = {"name": name, "clean": [tok.decode([int(i)]) for i in lg_clean[0].topk(5).indices.tolist()]}
        for alpha in (1.0, 2.0):
            eds = []
            for l in ws:
                V = ops.atoms(l, [s_id, t_id], unit=True).float()  # [2, D]
                P = torch.linalg.pinv(V.T)  # [2, D]
                c_cl = cap[l].float() @ P.T  # [1, T, 2]
                c_tgt = c_cl + alpha * (c_cl.flip(-1) - c_cl)
                T_exp = b.ids.shape[1]

                def make_clamp(V_=V, P_=P, ct_=c_tgt, Te=T_exp):
                    def fn(resid):
                        if resid.shape[1] != Te:
                            return resid
                        rf = resid.float()
                        c_cur = rf @ P_.T
                        return (rf + (ct_ - c_cur) @ V_).to(resid.dtype)
                    return fn

                eds.append((l, make_clamp()))
            lg_sw, _ = lm.next_logits(b, edits=eds)
            res_p[f"clamped_24_59_a{int(alpha)}"] = [tok.decode([int(i)]) for i in lg_sw[0].topk(5).indices.tolist()]
        pos_out.append(res_p)
        print(f"POS {name}: clean={res_p['clean'][:3]} | a1={res_p['clamped_24_59_a1'][:3]} | a2={res_p['clamped_24_59_a2'][:3]}", flush=True)
        del b, cap

    # ------------------------------------------------------------------
    # (B) Run 21 stories (d2 & d3, 120 items)
    # ------------------------------------------------------------------
    data = json.loads(Path("/root/lw600_items/run21_items_v1.json").read_text())
    stories_by_id = {s["id"]: s for s in data["stories"]}
    items = [it for it in R62.build_r21_items(data, smoke=False) if int(it["depth"]) in (2, 3)]

    def firsts(phrases):
        ws_ = [str(p).split()[0] for p in phrases if p and str(p).split()]
        return [t for t in R2._first_ids(lm, ws_) if tok.decode([t]).strip()]

    def split_shared(a, b):
        sh = set(a) & set(b)
        return [x for x in a if x not in sh], [x for x in b if x not in sh]

    def char_span_to_toks(prompt: str, c0: int, c1: int) -> list[int]:
        b = lm.encode([prompt], offsets=True)
        shift = len(b.texts[0]) - len(prompt)
        return [i for i, (s, e) in enumerate(b.offsets[0]) if s != e and s < c1 + shift and e > c0 + shift]

    INFO, ROWS = [], []
    for n_, it in enumerate(items):
        st = stories_by_id[it["story_id"]]
        asked_idx = int(st["asked"])
        e2_s_str, e2_t_str = it["asked_chain"][2], it["foil_chain"][2]
        e3_s_str, e3_t_str = it["asked_chain"][3], it["foil_chain"][3]
        e2_s = int(tok(" " + e2_s_str, add_special_tokens=False).input_ids[0])
        e2_t = int(tok(" " + e2_t_str, add_special_tokens=False).input_ids[0])
        e3_s = int(tok(" " + e3_s_str, add_special_tokens=False).input_ids[0])
        e3_t = int(tok(" " + e3_t_str, add_special_tokens=False).input_ids[0])
        gf, ff = split_shared(firsts([it["answer"]] + list(it["accept"])), firsts([it["foil"]]))

        sent_l2_asked = [s["text"] for s in st["sentences"] if s["chain"] == asked_idx and s["link"] == 2][0]
        sent_l3_both = [s["text"] for s in st["sentences"] if s["link"] == 3]

        def compute_spans(full_prompt: str, n_toks: int) -> dict[str, list[int]]:
            i_l2 = full_prompt.find(sent_l2_asked)
            i_tok = sent_l2_asked.lower().rfind(e2_s_str.lower())
            i_q = full_prompt.find("Question:")
            q_toks = char_span_to_toks(full_prompt, i_q, len(full_prompt))
            q_start = q_toks[0]
            sp_l2_tok = char_span_to_toks(full_prompt, i_l2 + i_tok, i_l2 + i_tok + len(e2_s_str))
            sp_l2_sent = char_span_to_toks(full_prompt, i_l2, i_l2 + len(sent_l2_asked))
            sp_l3_both = []
            for s3 in sent_l3_both:
                i3 = full_prompt.find(s3)
                sp_l3_both.extend(char_span_to_toks(full_prompt, i3, i3 + len(s3)))
            return {
                "q": list(range(q_start, n_toks)),
                "all": list(range(n_toks)),
                "link2_tok": sp_l2_tok,
                "link2_sent": sp_l2_sent,
                "link3_both": sorted(set(sp_l3_both)),
            }

        rmap = {}
        for kind, raw_p, order in (
            ("free", R62.FREE_Q.format(story=it["story"], question=it["question"]), None),
            ("ab0", R62.AB_Q.format(story=it["story"], question=it["question"], x=it["answer_disp"], y=it["foil_disp"]), 0),
            ("ab1", R62.AB_Q.format(story=it["story"], question=it["question"], x=it["foil_disp"], y=it["answer_disp"]), 1),
        ):
            txt = lm.chat(raw_p)
            ids = lm.encode([txt]).ids[0].tolist()
            spans = compute_spans(txt, len(ids))
            r = {"key": len(ROWS), "item": n_, "kind": kind, "order": order, "text": txt, "ids": ids, "spans": spans}
            ROWS.append(r)
            rmap[kind] = r["key"]

        INFO.append({"id": it["id"], "depth": int(it["depth"]), "pairs": {"mid2": [e2_s, e2_t], "ans": [e3_s, e3_t]}, "gf": gf, "ff": ff, "rows": rmap})

    uid = sorted({t for info in INFO for p in info["pairs"].values() for t in p})
    UPOS = {t: j for j, t in enumerate(uid)}
    uid_t = torch.as_tensor(uid, device=dev)
    ATOM = {l: ops.atoms(l, uid_t, unit=True).float().contiguous() for l in all_layers}
    LLA = LLOP.ll_atoms(ops, uid_t[:, None])[:, 0].float().contiguous()
    RND_CACHE = {}

    def rnd_vecs(item_idx: int, layer: int):
        key = (item_idx, layer)
        if key not in RND_CACHE:
            g = torch.Generator().manual_seed(62_600_000 + 1000 * item_idx + layer)
            v = torch.randn(2, D, generator=g)
            RND_CACHE[key] = (v / v.norm(dim=-1, keepdim=True)).to(dev)
        return RND_CACHE[key]

    def batch_of(seqs):
        L = max(len(s) for s in seqs)
        ids = torch.full((len(seqs), L), pad_id, dtype=torch.long)
        att = torch.zeros((len(seqs), L), dtype=torch.long)
        for j, s in enumerate(seqs):
            ids[j, : len(s)] = torch.tensor(s)
            att[j, : len(s)] = 1
        return Batch(["" for _ in seqs], ids.to(dev), att.to(dev), att.sum(1).to(dev))

    all_keys = list(range(len(ROWS)))
    key_groups = [[all_keys[j] for j in g] for g in token_batches(lm, [ROWS[k]["text"] for k in all_keys], max_tokens=10000, max_rows=192)]

    # Capture clean activations ONCE per batch group (keep only projected clean coords per (kind, target)!)
    # Even simpler: capture clean acts per batch group on CPU/GPU and run all conditions per batch group!
    out_by_cond = {c[0]: {} for c in CONDS}
    t_run = time.time()
    for gi, g_ in enumerate(key_groups):
        rows_ = [ROWS[k] for k in g_]
        b = batch_of([r["ids"] for r in rows_])
        cap_clean = lm.run(b, capture=all_layers).acts  # dict[layer -> [B, T, D] on GPU]
        lg_clean, _ = lm.next_logits(b)
        lg_clean = lg_clean.float()
        B, Tn = b.ids.shape

        def record_logits(cname, lg):
            for j, r in enumerate(rows_):
                info = INFO[r["item"]]
                if r["kind"] == "free":
                    top = int(lg[j].argmax())
                    lp = lg[j].log_softmax(-1)
                    lo = float(torch.logsumexp(lp[info["ff"]], 0) - torch.logsumexp(lp[info["gf"]], 0))
                    out_by_cond[cname][r["key"]] = {
                        "top_foil": int(top in set(info["ff"])),
                        "top_gold": int(top in set(info["gf"])),
                        "lo": lo,
                    }
                else:
                    z = float(torch.logsumexp(lg[j][AB["A"]], 0) - torch.logsumexp(lg[j][AB["B"]], 0))
                    out_by_cond[cname][r["key"]] = {"z": z}

        record_logits("clean", lg_clean)

        for cname, kind, target, span_key, layers, alpha in CONDS:
            if kind == "clean":
                continue
            m = torch.zeros((B, Tn), dtype=torch.bool, device=dev)
            for j, r in enumerate(rows_):
                for p in r["spans"][span_key]:
                    if p < Tn:
                        m[j, p] = True
            sel = m.nonzero(as_tuple=False)  # [M, 2]
            r_idx = sel[:, 0]
            p_idx = sel[:, 1]

            eds = []
            for l in layers:
                if kind == "J":
                    idx = torch.as_tensor([[UPOS[t] for t in INFO[r["item"]]["pairs"][target]] for r in rows_], device=dev)
                    V_bank = ATOM[l][idx]  # [B, 2, D]
                elif kind == "LL":
                    idx = torch.as_tensor([[UPOS[t] for t in INFO[r["item"]]["pairs"][target]] for r in rows_], device=dev)
                    V_bank = LLA[idx]
                else:
                    V_bank = torch.stack([rnd_vecs(r["item"], l) for r in rows_], dim=0)
                P_bank = pinv_proj(V_bank)  # [B, 2, D]
                h_cl = cap_clean[l][r_idx, p_idx].float()  # [M, D]
                c_cl = (P_bank[r_idx] * h_cl.unsqueeze(1)).sum(-1)  # [M, 2]
                c_tgt = c_cl + float(alpha) * (c_cl.flip(-1) - c_cl)  # [M, 2]

                def make_clamp_fn(Pb=P_bank, Vb=V_bank, ct=c_tgt, ri=r_idx, pi=p_idx, Te=Tn):
                    def fn(resid):
                        if resid.shape[1] != Te or ri.numel() == 0:
                            return resid
                        h = resid[ri, pi].float()
                        c_cur = (Pb[ri] * h.unsqueeze(1)).sum(-1)
                        delta = ((ct - c_cur).unsqueeze(-1) * Vb[ri]).sum(1)
                        out_ = resid.clone()
                        out_[ri, pi] = (h + delta).to(resid.dtype)
                        return out_
                    return fn

                eds.append((l, make_clamp_fn()))

            lg, _ = lm.next_logits(b, edits=eds)
            record_logits(cname, lg.float())
            del lg, eds

        del b, cap_clean, lg_clean
        torch.cuda.empty_cache()
        print(f"[{time.time()-t0:5.1f}s] batch {gi+1}/{len(key_groups)} done", flush=True)

    summary = {}
    for cname, *_ in CONDS:
        out_rows = out_by_cond[cname]
        c_sum = {}
        for d_ in (2, 3):
            sub = [info for info in INFO if info["depth"] == d_]
            fr = [out_rows[x["rows"]["free"]] for x in sub]
            ab = [R62.summarize_ab(out_rows[x["rows"]["ab0"]]["z"], out_rows[x["rows"]["ab1"]]["z"]) for x in sub]
            c_sum[f"d{d_}"] = {
                "top_foil": float(np.mean([x["top_foil"] for x in fr])),
                "top_gold": float(np.mean([x["top_gold"] for x in fr])),
                "lo_swap": float(np.mean([x["lo"] for x in fr])),
                "ab_swap": float(np.mean([x["pick_swap_both"] for x in ab])),
                "ab_orig": float(np.mean([x["pick_orig_both"] for x in ab])),
                "ab_lo": float(np.mean([x["lo_swap"] for x in ab])),
            }
        summary[cname] = c_sum
        print(
            f"{cname:28s}: "
            f"d2 foil={c_sum['d2']['top_foil']:.3f} gold={c_sum['d2']['top_gold']:.3f} lo={c_sum['d2']['lo_swap']:+.2f} ab={c_sum['d2']['ab_swap']:.3f} | "
            f"d3 foil={c_sum['d3']['top_foil']:.3f} gold={c_sum['d3']['top_gold']:.3f} lo={c_sum['d3']['lo_swap']:+.2f} ab={c_sum['d3']['ab_swap']:.3f}",
            flush=True,
        )
    return {"pos_controls": pos_out, "summary": summary, "wall_s": time.time() - t0}


@app.local_entrypoint()
def main():
    res = run_clamped.remote()
    Path("results/lw600/run62/run62c_clamped_swap.json").write_text(json.dumps(res, indent=2))
    print(f"\nDone in {res['wall_s']/60:.2f}m. Saved results/lw600/run62/run62c_clamped_swap.json")
