"""lw600 Run 62d. Same Run 21 stories (52 stories with distinct e2 first letters), 3 tasks for the SAME
unspoken intermediate e2 (e.g. bathroom vs pantry):
  - chain        : e1 -> e2 -> e3 (pure in-context chain, Run 21 d2)
  - first_letter : e1 -> e2 -> first_letter(e2) (in-context hop + parametric/lexical property of unspoken e2)
  - name_e2      : e1 -> e2 (direct verbal report of e2)

Tests both clean J-lens loading/rank of e2 AND true clamped Gurnee et al. lens-coordinate swapping (e2 <-> e2').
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

app = modal.App("lw600-r62d-ic-param")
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

DIAG_LAYERS = [24, 28, 32, 36, 40, 44, 48, 52, 56, 59]
WS_LAYERS = list(range(24, 60))

CONDS = [
    ("clean", "clean", None, [], 0.0),
    ("J|q|24-59|a1", "J", "q", list(range(24, 60)), 1.0),
    ("J|q|24-59|a2", "J", "q", list(range(24, 60)), 2.0),
    ("J|all|24-59|a1", "J", "all", list(range(24, 60)), 1.0),
    ("J|q|24-39|a1", "J", "q", list(range(24, 40)), 1.0),
    ("J|q|40-59|a1", "J", "q", list(range(40, 60)), 1.0),
    ("LL|q|24-59|a1", "LL", "q", list(range(24, 60)), 1.0),
    ("RND|q|24-59|a1", "RND", "q", list(range(24, 60)), 1.0),
]


def make_questions(schema: str, e1: str) -> tuple[str, str]:
    """Return (first_letter_q, name_e2_q) for a Run 21 story's e1 -> e2 link."""
    if schema == "storage":
        return (
            f"What is the first letter of the room that the {e1} is in?\nAnswer with one letter.",
            f"Which room is the {e1} in?\nAnswer with one word.",
        )
    if schema == "workplace":
        return (
            f"What is the first letter of the office name that the {e1} team is based in?\nAnswer with one letter.",
            f"Which office is the {e1} team based in?\nAnswer with one word.",
        )
    if schema == "garden":
        return (
            f"What is the first letter of the greenhouse name that the {e1} pot is in?\nAnswer with one letter.",
            f"Which greenhouse is the {e1} pot in?\nAnswer with one word.",
        )
    if schema == "travel":
        return (
            f"What is the first letter of the station name that the {e1} is at?\nAnswer with one letter.",
            f"Which station is the {e1} at?\nAnswer with one word.",
        )
    raise KeyError(schema)


def pinv_proj(V):
    import torch
    G = torch.bmm(V, V.transpose(1, 2))
    return torch.bmm(torch.linalg.pinv(G), V)


@app.function(
    image=image, gpu="H100", volumes={"/cache": hf_vol}, secrets=SECRETS,
    timeout=420, startup_timeout=1200, memory=98304, cpu=8, scaledown_window=2,
)
def run_ic_vs_param() -> dict:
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
    ops = LensOps(lm, lens, cache_layers=len(WS_LAYERS) + 2)
    tok = lm.tok
    dev, D = lm.device, lm.d_model
    pad_id = int(tok.pad_token_id)
    print(f"Loaded in {time.time()-t0:.1f}s", flush=True)

    data = json.loads(Path("/root/lw600_items/run21_items_v1.json").read_text())
    stories = [s for s in data["stories"] if s["chains"][0][2][0].upper() != s["chains"][1][2][0].upper()]
    items_d2 = {it["story_id"]: it for it in R62.build_r21_items(data, smoke=False) if int(it["depth"]) == 2}

    def firsts(phrases):
        ws_ = [str(p).split()[0] for p in phrases if p and str(p).split()]
        return [t for t in R2._first_ids(lm, ws_) if tok.decode([t]).strip()]

    def letter_ids(ch: str) -> list[int]:
        c_up, c_lo = ch.upper(), ch.lower()
        return R2._single_ids(lm, [c_up, " " + c_up, c_lo, " " + c_lo])

    def split_shared(a, b):
        sh = set(a) & set(b)
        return [x for x in a if x not in sh], [x for x in b if x not in sh]

    def q_start_pos(prompt: str) -> int:
        i0 = prompt.find("Question:")
        b = lm.encode([prompt], offsets=True)
        shift = len(b.texts[0]) - len(prompt)
        for idx, (s, e) in enumerate(b.offsets[0]):
            if s != e and e > i0 + shift:
                return idx
        raise RuntimeError("Question: not found")

    ROWS = []
    for n_, st in enumerate(stories):
        it = items_d2[st["id"]]
        ac, fc = it["asked_chain"], it["foil_chain"]
        e1, e2_s, e3_s = ac[1], ac[2], ac[3]
        e2_t, e3_t = fc[2], fc[3]
        t_s = int(tok(" " + e2_s, add_special_tokens=False).input_ids[0])
        t_t = int(tok(" " + e2_t, add_special_tokens=False).input_ids[0])
        fl_q, nm_q = make_questions(st["schema"], e1)

        task_specs = [
            ("chain", f"{st['story']}\n\nQuestion: {it['question']}\nAnswer with one word.", *split_shared(firsts([e3_s]), firsts([e3_t]))),
            ("first_letter", f"{st['story']}\n\nQuestion: {fl_q}", *split_shared(letter_ids(e2_s[0]), letter_ids(e2_t[0]))),
            ("name_e2", f"{st['story']}\n\nQuestion: {nm_q}", *split_shared(firsts([e2_s]), firsts([e2_t]))),
        ]
        for tname, raw_p, gf, ff in task_specs:
            txt = lm.chat(raw_p)
            ids = lm.encode([txt]).ids[0].tolist()
            ROWS.append({
                "key": len(ROWS), "story_idx": n_, "story_id": st["id"], "task": tname,
                "pair": [t_s, t_t], "gf": gf, "ff": ff,
                "text": txt, "ids": ids, "q_start": q_start_pos(txt),
            })

    uid = sorted({t for r in ROWS for t in r["pair"]})
    UPOS = {t: j for j, t in enumerate(uid)}
    uid_t = torch.as_tensor(uid, device=dev)
    ATOM = {l: ops.atoms(l, uid_t, unit=True).float().contiguous() for l in WS_LAYERS}
    LLA = LLOP.ll_atoms(ops, uid_t[:, None])[:, 0].float().contiguous()
    RND_CACHE = {}

    def rnd_vecs(story_idx: int, layer: int):
        key = (story_idx, layer)
        if key not in RND_CACHE:
            g = torch.Generator().manual_seed(62_700_000 + 1000 * story_idx + layer)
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

    out_by_cond = {c[0]: {} for c in CONDS}
    clean_diag = {"chain": {}, "first_letter": {}, "name_e2": {}}

    for gi, g_ in enumerate(key_groups):
        rows_ = [ROWS[k] for k in g_]
        b = batch_of([r["ids"] for r in rows_])
        cap_clean = lm.run(b, capture=WS_LAYERS).acts
        lg_clean, _ = lm.next_logits(b)
        lg_clean = lg_clean.float()
        B, Tn = b.ids.shape
        lengths = b.lengths.tolist()

        # Clean J-lens diagnostics for e2 (final token AND q_min across question tokens)
        for l in DIAG_LAYERS:
            for j, r in enumerate(rows_):
                t_s, t_t = r["pair"]
                qs, le = int(r["q_start"]), int(lengths[j])
                h_q = cap_clean[l][j, qs:le].float()  # [Tq, D]
                z_q = ops.readout(h_q, l)  # [Tq, V]
                z_q[:, ~ops.valid] = float("-inf")
                rk_s = (z_q > z_q[:, t_s : t_s + 1]).sum(-1) + 1  # [Tq]
                rk_t = (z_q > z_q[:, t_t : t_t + 1]).sum(-1) + 1
                h_fin = h_q[-1]
                hn = h_fin.norm().clamp_min(1e-9)
                v_s, v_t = ATOM[l][UPOS[t_s]], ATOM[l][UPOS[t_t]]
                clean_diag[r["task"]].setdefault(str(l), []).append({
                    "fin_s": int(rk_s[-1]), "fin_t": int(rk_t[-1]),
                    "qmin_s": int(rk_s.min()), "qmin_t": int(rk_t.min()),
                    "cos_s": float((h_fin * v_s).sum() / hn),
                    "cos_t": float((h_fin * v_t).sum() / hn),
                })

        def record(cname, lg):
            for j, r in enumerate(rows_):
                top = int(lg[j].argmax())
                lp = lg[j].log_softmax(-1)
                lo = float(torch.logsumexp(lp[r["ff"]], 0) - torch.logsumexp(lp[r["gf"]], 0))
                out_by_cond[cname][r["key"]] = {
                    "top_foil": int(top in set(r["ff"])),
                    "top_gold": int(top in set(r["gf"])),
                    "lo": lo,
                }

        record("clean", lg_clean)

        for cname, kind, pos_mode, layers, alpha in CONDS:
            if kind == "clean":
                continue
            if pos_mode == "all":
                m = b.attn.bool()
            else:
                m = torch.zeros((B, Tn), dtype=torch.bool, device=dev)
                for j, r in enumerate(rows_):
                    m[j, int(r["q_start"]) : int(lengths[j])] = True
            sel = m.nonzero(as_tuple=False)
            r_idx, p_idx = sel[:, 0], sel[:, 1]
            eds = []
            for l in layers:
                if kind == "J":
                    idx = torch.as_tensor([[UPOS[t] for t in r["pair"]] for r in rows_], device=dev)
                    V_bank = ATOM[l][idx]
                elif kind == "LL":
                    idx = torch.as_tensor([[UPOS[t] for t in r["pair"]] for r in rows_], device=dev)
                    V_bank = LLA[idx]
                else:
                    V_bank = torch.stack([rnd_vecs(r["story_idx"], l) for r in rows_], dim=0)
                P_bank = pinv_proj(V_bank)
                h_cl = cap_clean[l][r_idx, p_idx].float()
                c_cl = (P_bank[r_idx] * h_cl.unsqueeze(1)).sum(-1)
                c_tgt = c_cl + float(alpha) * (c_cl.flip(-1) - c_cl)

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
            record(cname, lg.float())
            del lg, eds

        del b, cap_clean, lg_clean
        torch.cuda.empty_cache()

    # Aggregate results
    summary = {}
    for cname, *_ in CONDS:
        summary[cname] = {}
        for tname in ("chain", "first_letter", "name_e2"):
            rs = [out_by_cond[cname][r["key"]] for r in ROWS if r["task"] == tname]
            summary[cname][tname] = {
                "n": len(rs),
                "top_foil": float(np.mean([x["top_foil"] for x in rs])),
                "top_gold": float(np.mean([x["top_gold"] for x in rs])),
                "lo_swap": float(np.mean([x["lo"] for x in rs])),
            }

    diag_summary = {}
    for tname in ("chain", "first_letter", "name_e2"):
        diag_summary[tname] = {}
        for l in DIAG_LAYERS:
            xs = clean_diag[tname][str(l)]
            diag_summary[tname][str(l)] = {
                "fin_med": int(np.median([x["fin_s"] for x in xs])),
                "qmin_med": int(np.median([x["qmin_s"] for x in xs])),
                "qmin_top10": int(sum(1 for x in xs if x["qmin_s"] <= 10)),
                "dcos": float(np.mean([x["cos_s"] - x["cos_t"] for x in xs])),
            }

    print("\n=== SWAP RESULTS (52 RUN 21 STORIES, SAME e2 <-> e2' SWAP) ===", flush=True)
    for cname, *_ in CONDS:
        s = summary[cname]
        print(
            f"{cname:16s} | "
            f"chain: foil={s['chain']['top_foil']:.3f} gold={s['chain']['top_gold']:.3f} lo={s['chain']['lo_swap']:+6.2f} | "
            f"first_letter: foil={s['first_letter']['top_foil']:.3f} gold={s['first_letter']['top_gold']:.3f} lo={s['first_letter']['lo_swap']:+6.2f} | "
            f"name_e2: foil={s['name_e2']['top_foil']:.3f} gold={s['name_e2']['top_gold']:.3f} lo={s['name_e2']['lo_swap']:+6.2f}",
            flush=True,
        )

    print("\n=== CLEAN J-LENS RANK OF e2 (fin_med / qmin_med / qmin<=10 / dcos) ===", flush=True)
    for l in DIAG_LAYERS:
        ls = str(l)
        parts = []
        for tname in ("chain", "first_letter", "name_e2"):
            x = diag_summary[tname][ls]
            parts.append(f"{tname[:5]}:{x['fin_med']:6d}/{x['qmin_med']:5d} ({x['qmin_top10']:2d}/52) {x['dcos']:+.4f}")
        print(f"L{l:2d} | " + " | ".join(parts), flush=True)

    return {"n_stories": len(stories), "summary": summary, "diag_summary": diag_summary, "wall_s": time.time() - t0}


@app.local_entrypoint()
def main():
    res = run_ic_vs_param.remote()
    Path("results/lw600/run62/run62d_ic_vs_param.json").write_text(json.dumps(res, indent=2))
    print(f"\nDone in {res['wall_s']/60:.2f}m. Saved results/lw600/run62/run62d_ic_vs_param.json")
