"""Naturally low-cosine / near-orthogonal intermediate-to-answer benchmark (mean vs zero vs random vector).

Isolates 4 task families where the intermediate concept and final answer live in near-orthogonal
subspaces (e.g., `spider -> 8`, `Paris -> P`, `12 -> 17`, and Anthropic's lowest-cos items),
so there is little/no shared answer-intermediate direction to disentangle.

Tests (with whitespace/case-tolerant 4-token scoring so zero formatting artifacts):
  - `zero`               : raw zero-target top-k=10 J-space ablation
  - `mean`               : raw mean-target top-k=10 J-space ablation
  - `rand_vec_mean`      : matched-norm random vector perturbation (exact same L2 norm as `mean`, 3 seeds)
  - `rand_atoms_mean`    : matched k=10 random J-lens atoms, mean-target (3 seeds)
  - `prot1_mean`         : gold-only protected (EK=1) mean-target top-k=10
  - `rand_vec_prot1_mean`: matched-norm random vector orth to e1 (exact same L2 norm as `prot1_mean`, 3 seeds)

Run from workspace root:
  MODAL_CONFIG_PATH="$PWD/modal.toml" "$HOME/.modal_venv/bin/modal" run paper_A/jabl/run_lowcos_benchmark.py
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
DATA_DIR = V1 / "src" / "jsp" / "data"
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
    "qwen32": {
        "model_id": "Qwen/Qwen3-32B",
        "jlens": (
            "neuronpedia/jacobian-lens",
            "qwen3-32b/jlens/Salesforce-wikitext/Qwen3-32B_jacobian_lens.pt",
            ["main"],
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

K = 10
SEEDS = [0, 1, 2]
MAX_NEW = 4
H100_USD_PER_HOUR = 4.84


def _build_lowcos_tasks() -> dict[str, list[dict]]:
    # 1. Entity -> Number (40 items: e.g. spider -> 8, December -> 12, octagon -> 8)
    e2n_raw = [
        ("The number of legs on the arachnid that spins a web is", "spider", "8"),
        ("The number of legs on the insect that makes honey is", "bee", "6"),
        ("The number of legs on the insect that marches in colonies is", "ant", "6"),
        ("The number of arms on the sea creature with ink and suction cups is", "octopus", "8"),
        ("The number of legs on the farm animal that says moo is", "cow", "4"),
        ("The number of legs on the bird that lays breakfast eggs is", "chicken", "2"),
        ("The number of sides on a standard red stop sign is", "octagon", "8"),
        ("The number of sides on the shape of the Great Pyramids' faces is", "triangle", "3"),
        ("The number of sides on a honeycomb cell is", "hexagon", "6"),
        ("The number of sides on the U.S. military headquarters building is", "pentagon", "5"),
        ("The number of wheels on a standard unicycle is", "unicycle", "1"),
        ("The number of wheels on a standard bicycle is", "bicycle", "2"),
        ("The number of wheels on a child's tricycle is", "tricycle", "3"),
        ("The month number in which Christmas is celebrated is", "December", "12"),
        ("The month number in which Halloween is celebrated is", "October", "10"),
        ("The month number in which Valentine's Day is celebrated is", "February", "2"),
        ("The month number in which U.S. Independence Day is celebrated is", "July", "7"),
        ("The month number in which New Year's Day is celebrated is", "January", "1"),
        ("The month number in which April Fools' Day is celebrated is", "April", "4"),
        ("The number of days in the shortest month of a non-leap year is", "February", "28"),
        ("The number of letters in the word for the color of a clear daytime sky is", "blue", "4"),
        ("The number of letters in the word for the color of fresh snow is", "white", "5"),
        ("The number of letters in the word for the color of grass is", "green", "5"),
        ("The number of letters in the word for the color of a stop sign is", "red", "3"),
        ("The number of letters in the word for the capital of France is", "Paris", "5"),
        ("The number of letters in the word for the capital of Italy is", "Rome", "4"),
        ("The number of letters in the word for the capital of Japan is", "Tokyo", "5"),
        ("The number of letters in the word for the capital of Egypt is", "Cairo", "5"),
        ("The atomic number of the lightest chemical element is", "hydrogen", "1"),
        ("The atomic number of the gas used to fill party balloons is", "helium", "2"),
        ("The atomic number of the element that diamonds are made of is", "carbon", "6"),
        ("The atomic number of the gas humans breathe in to survive is", "oxygen", "8"),
        ("The atomic number of the gas that makes up 78% of Earth's air is", "nitrogen", "7"),
        ("The number of strings on a standard violin is", "violin", "4"),
        ("The number of strings on a standard acoustic guitar is", "guitar", "6"),
        ("The number of players on a basketball team on the court at once is", "basketball", "5"),
        ("The number of players on a soccer team on the field at once is", "soccer", "11"),
        ("The number of rings in the symbol of the Olympic Games is", "Olympics", "5"),
        ("The number of points on a standard compass rose (N, S, E, W) is", "cardinal", "4"),
        ("The boiling point of water at sea level in Celsius is", "water", "100"),
    ]
    entity_to_number = [{"id": f"e2n_{i}", "prompt": f"Fact: {p}", "intermediate": inter, "answer": ans} for i, (p, inter, ans) in enumerate(e2n_raw)]

    # 2. Entity -> First Letter (40 items: algorithmic bridge, e.g. Paris -> P, Mercury -> M)
    e2l_raw = [
        ("The capital of France starts with the letter", "Paris", "P"),
        ("The capital of Japan starts with the letter", "Tokyo", "T"),
        ("The capital of Italy starts with the letter", "Rome", "R"),
        ("The capital of Egypt starts with the letter", "Cairo", "C"),
        ("The capital of Germany starts with the letter", "Berlin", "B"),
        ("The capital of Spain starts with the letter", "Madrid", "M"),
        ("The capital of Russia starts with the letter", "Moscow", "M"),
        ("The capital of Greece starts with the letter", "Athens", "A"),
        ("The capital of Norway starts with the letter", "Oslo", "O"),
        ("The capital of Canada starts with the letter", "Ottawa", "O"),
        ("The capital of Ireland starts with the letter", "Dublin", "D"),
        ("The capital of Poland starts with the letter", "Warsaw", "W"),
        ("The capital of Portugal starts with the letter", "Lisbon", "L"),
        ("The capital of Austria starts with the letter", "Vienna", "V"),
        ("The capital of Sweden starts with the letter", "Stockholm", "S"),
        ("The capital of Thailand starts with the letter", "Bangkok", "B"),
        ("The capital of Kenya starts with the letter", "Nairobi", "N"),
        ("The capital of Peru starts with the letter", "Lima", "L"),
        ("The capital of Cuba starts with the letter", "Havana", "H"),
        ("The capital of Australia starts with the letter", "Canberra", "C"),
        ("The planet closest to the Sun starts with the letter", "Mercury", "M"),
        ("The largest planet in our solar system starts with the letter", "Jupiter", "J"),
        ("The Red Planet starts with the letter", "Mars", "M"),
        ("The planet famous for its rings starts with the letter", "Saturn", "S"),
        ("The furthest known planet from the Sun starts with the letter", "Neptune", "N"),
        ("The largest ocean on Earth starts with the letter", "Pacific", "P"),
        ("The longest river in Africa starts with the letter", "Nile", "N"),
        ("The largest hot desert in the world starts with the letter", "Sahara", "S"),
        ("The tallest mountain on Earth starts with the letter", "Everest", "E"),
        ("The chemical element with symbol Au starts with the letter", "Gold", "G"),
        ("The chemical element with symbol Ag starts with the letter", "Silver", "S"),
        ("The chemical element with symbol Fe starts with the letter", "Iron", "I"),
        ("The chemical element with symbol Na starts with the letter", "Sodium", "S"),
        ("The chemical element with symbol K starts with the letter", "Potassium", "P"),
        ("The chemical element with symbol Cu starts with the letter", "Copper", "C"),
        ("The currency of Japan starts with the letter", "Yen", "Y"),
        ("The currency of the United Kingdom starts with the letter", "Pound", "P"),
        ("The currency of India starts with the letter", "Rupee", "R"),
        ("The currency of Mexico starts with the letter", "Peso", "P"),
        ("The language spoken in Brazil starts with the letter", "Portuguese", "P"),
    ]
    entity_to_letter = [{"id": f"e2l_{i}", "prompt": f"Fact: {p}", "intermediate": inter, "answer": ans} for i, (p, inter, ans) in enumerate(e2l_raw)]

    # 3. Two-step arithmetic (40 items: pure algorithmic bridge, intermediate != answer)
    arith_pairs = [
        (3, 4, 5), (2, 7, 6), (4, 5, 3), (6, 3, 7), (5, 5, 4), (7, 3, 8), (8, 2, 9), (9, 3, 4),
        (4, 6, 5), (5, 7, 2), (6, 6, 8), (7, 4, 3), (8, 3, 5), (9, 2, 7), (3, 8, 6), (4, 7, 9),
        (5, 6, 7), (6, 4, 9), (7, 5, 4), (8, 4, 6), (9, 4, 3), (3, 9, 5), (4, 8, 7), (5, 8, 3),
        (6, 7, 5), (7, 6, 8), (8, 5, 4), (9, 5, 6), (3, 7, 8), (4, 9, 5), (5, 9, 2), (6, 8, 3),
        (7, 7, 6), (8, 6, 5), (9, 6, 4), (2, 9, 7), (3, 6, 9), (4, 4, 7), (6, 5, 8), (7, 2, 9),
    ]
    two_step_arith = [
        {
            "id": f"ar_{i}",
            "prompt": f"Math: ({a} * {b}) + {c} =",
            "intermediate": str(a * b),
            "answer": str(a * b + c),
        }
        for i, (a, b, c) in enumerate(arith_pairs)
    ]

    # 4. Anthropic 149 two-hop (we will filter to naturally low-cos subset |cos| < 0.15 per model, plus report full)
    mh = json.load(open("/root/data/lens-eval-multihop.json"))["items"]
    ps = json.load(open("/root/data/probe-swap.json"))["items"]
    by_p = {}
    for it in mh:
        ints = it.get("intermediates") or []
        by_p[it["prompt"].strip()] = {"id": it["name"], "prompt": it["prompt"], "intermediate": ints[0] if ints else "", "answer": it["target"]}
    for it in ps:
        k = it["prompt"].strip()
        if k not in by_p:
            by_p[k] = {"id": it["name"], "prompt": it["prompt"], "intermediate": it.get("intermediate", ""), "answer": it["answer"]}
    anth_all = list(by_p.values())

    return {
        "entity_to_number": entity_to_number,
        "entity_to_letter": entity_to_letter,
        "two_step_arith": two_step_arith,
        "anth_twohop": anth_all,
    }


def _norm_match(gen_text: str, answer: str) -> bool:
    g = gen_text.lstrip(" \t\r\n\"'`*:-")
    a = answer.strip()
    if not g or not a:
        return False
    gl, al = g.lower(), a.lower()
    if not gl.startswith(al):
        return False
    if len(al) <= 2 and len(gl) > len(al) and gl[len(al)].isalnum():
        return False
    return True


def _orth_vec_against_single(u, e_vec):
    import torch

    e1 = e_vec[:, 0, :]
    u_perp = u - (u * e1).sum(dim=-1, keepdim=True) * e1
    return u_perp / u_perp.norm(dim=-1, keepdim=True).clamp_min(1e-8)


def _make_edit(ops, layer: int, k: int, mask, ex1, mode: str, mu_l, cls, fo, *, seed: int = 0, pos_chunk: int = 512):
    import torch
    from jsp import interv
    import run_ablation_methods_all as base

    gen = torch.Generator().manual_seed(seed + 7919 * layer)
    valid_ids = ops.valid.nonzero(as_tuple=False).squeeze(-1)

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
        v_dev = valid_ids.to(dev)

        for s in range(0, h.shape[0], pos_chunk):
            hc = h[s : s + pos_chunk]
            mc = mu[s : s + pos_chunk]
            ex = ex1.to(dev)[rows_all[s : s + pos_chunk], pos_all[s : s + pos_chunk]]

            if mode == "rand_atoms_mean":
                r_idx = torch.randint(0, v_dev.shape[0], (hc.shape[0], k), generator=gen).to(dev)
                R = ops.atoms(layer, v_dev[r_idx].reshape(-1)).reshape(hc.shape[0], k, -1)
                d = interv._remove_span(hc - mc, R)
            else:
                z = ops.readout(hc, layer)
                z[:, ~ops.valid] = float("-inf")
                z.scatter_(1, ex, float("-inf"))
                ids = z.topk(k, dim=-1).indices
                del z
                A = ops.atoms(layer, ids.reshape(-1)).reshape(hc.shape[0], k, -1)
                if mode == "zero":
                    d = interv._remove_span(hc, A)
                elif mode == "mean":
                    d = interv._remove_span(hc - mc, A)
                elif mode == "rand_vec_mean":
                    d0 = interv._remove_span(hc - mc, A)
                    u = torch.randn(d0.shape, generator=gen).to(dev)
                    u = u / u.norm(dim=-1, keepdim=True).clamp_min(1e-8)
                    d = u * d0.norm(dim=-1, keepdim=True)
                elif mode in ("prot1_mean", "rand_vec_prot1_mean"):
                    E = ops.atoms(layer, ex.reshape(-1)).reshape(hc.shape[0], 1, -1)
                    A_perp = base._orth_against_single(A, E)
                    d0 = interv._remove_span(hc - mc, A_perp)
                    if mode == "prot1_mean":
                        d = d0
                    else:
                        u = torch.randn(d0.shape, generator=gen).to(dev)
                        u = _orth_vec_against_single(u, E)
                        d = u * d0.norm(dim=-1, keepdim=True)
                else:
                    raise KeyError(mode)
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
    print(f"[{time.time()-t0:5.1f}s] Loaded {model_key} ({spec['model_id']}) band={band[0]}..{band[-1]}", flush=True)

    tasks_raw = _build_lowcos_tasks()
    cond_spec = [
        ("zero", [None]),
        ("mean", [None]),
        ("rand_vec_mean", SEEDS),
        ("rand_atoms_mean", SEEDS),
        ("prot1_mean", [None]),
        ("rand_vec_prot1_mean", SEEDS),
    ]
    task_results = {}

    for ti, (tname, raw_items) in enumerate(tasks_raw.items()):
        cands = []
        for it in raw_items:
            fed, tid = base._cloze_fixed(lm, it["prompt"], it["answer"])
            int_id = base._cloze_fixed(lm, it["prompt"], it["intermediate"])[1] if it["intermediate"] else -1
            cands.append({**it, "fed": fed, "target": tid, "int_id": int_id})

        # Filter to clean-correct (exact 1st token OR clean 4-token norm match)
        ok_clean = [False] * len(cands)
        for bidx in token_batches(lm, [c["fed"] for c in cands], max_tokens=12000, max_rows=64):
            b = lm.encode([cands[i]["fed"] for i in bidx])
            pred = lm.next_logits(b)[0].float().argmax(-1).tolist()
            for p, i in zip(pred, bidx):
                ok_clean[i] = (p == cands[i]["target"])
            del b
        items = [c for c, ok in zip(cands, ok_clean) if ok]
        n = len(items)
        if n < 10:
            print(f"  {model_key} {tname}: SKIPPED (n={n}/{len(cands)})", flush=True)
            task_results[tname] = {"n_raw": len(cands), "n": n, "skipped": True}
            continue

        # Measure band-mean |cos(v_int, v_ans)| for every clean-correct item
        ans_ids = [it["target"] for it in items]
        int_ids = [it["int_id"] if it["int_id"] >= 0 else it["target"] for it in items]
        cos_sum = np.zeros(n, dtype=np.float64)
        for l in sample_layers:
            va = ops.atoms(l, ans_ids).float()
            vi = ops.atoms(l, int_ids).float()
            cos_sum += (va * vi).sum(dim=-1).abs().cpu().numpy()
        cos_vals = (cos_sum / len(sample_layers)).tolist()

        # For anth_twohop, isolate naturally low-cosine items (|cos| < 0.15, or lowest 30 if fewer)
        if tname == "anth_twohop":
            low_idx = [i for i, c in enumerate(cos_vals) if c < 0.15]
            if len(low_idx) < 25:
                low_idx = sorted(range(n), key=lambda i: cos_vals[i])[:25]
            items = [items[i] for i in low_idx]
            cos_vals = [cos_vals[i] for i in low_idx]
            n = len(items)
            tname_out = "anth_lowcos"
        else:
            tname_out = tname

        prompts = [it["fed"] for it in items]
        tgt = np.array([it["target"] for it in items], dtype=np.int64)
        fold = np.arange(n) % 2
        D = lm.d_model

        # Pass 1: cross-fitted position-class means
        acc = {l: torch.zeros(6, D, dtype=torch.float64, device=dev) for l in band}
        cnt = torch.zeros(6, dtype=torch.float64, device=dev)
        for idx in token_batches(lm, prompts, max_tokens=12000, max_rows=64):
            b = lm.encode([prompts[i] for i in idx])
            attn = b.attn.bool()
            cls = base._position_classes(attn)
            W = base._class_onehot(cls, torch.as_tensor(fold[idx], device=dev))
            cnt += W.sum((0, 1)).double()

            def _mk_obs(ll):
                def _obs(resid):
                    if resid.shape[1] != W.shape[1]:
                        return resid
                    acc[ll] += torch.einsum("btd,btc->cd", resid.float(), W.to(resid.device)).double()
                    return resid
                return _obs

            lm.run(b, edits=[(l, _mk_obs(l)) for l in band])
            del b
        MU = {l: (s / cnt[:, None]).float().reshape(2, 3, -1) for l, s in acc.items()}
        del acc

        # Pass 2: 4-token greedy generation scoring (whitespace/case tolerant) + exact 1st-token
        exact_res = {}
        gen4_res = {}
        for ci, (cname, seeds) in enumerate(cond_spec):
            ex_all = np.zeros(n, dtype=np.float64)
            g4_all = np.zeros(n, dtype=np.float64)
            for s in seeds:
                for bi, bidx in enumerate(token_batches(lm, prompts, max_tokens=10000, max_rows=32)):
                    cur_texts = [prompts[i] for i in bidx]
                    gen_ids = [[] for _ in bidx]
                    for step in range(MAX_NEW):
                        b = lm.encode(cur_texts)
                        attn = b.attn.bool()
                        cls = base._position_classes(attn)
                        fo = torch.as_tensor(1 - fold[bidx], device=dev)
                        ex1 = C.clean_top_tokens(lm, b, 1)
                        sd = S2._jab_seed(0 if s is None else int(s), 700 + ti * 20 + ci, bi * 10 + step, 1)
                        eds = [(l, _make_edit(ops, l, K, attn, ex1, cname, MU[l], cls, fo, seed=sd)) for l in band]
                        pred = lm.next_logits(b, edits=eds)[0].float().argmax(-1).tolist()
                        for r, pid in enumerate(pred):
                            gen_ids[r].append(pid)
                            cur_texts[r] = cur_texts[r] + lm.tok.decode([pid])
                        del b, ex1
                    for r, i in enumerate(bidx):
                        gtxt = lm.tok.decode(gen_ids[r])
                        ex_ok = int(gen_ids[r][0] == int(tgt[i]))
                        g4_ok = int(ex_ok or _norm_match(gtxt, items[i]["answer"]))
                        ex_all[i] += ex_ok / len(seeds)
                        g4_all[i] += g4_ok / len(seeds)
                    torch.cuda.empty_cache()
            exact_res[cname] = float(ex_all.mean())
            gen4_res[cname] = float(g4_all.mean())

        mean_cos = float(np.mean(cos_vals))
        task_results[tname_out] = {
            "n_raw": len(cands),
            "n": n,
            "mean_abs_cos_int_ans": mean_cos,
            "exact_1tok": exact_res,
            "gen4_norm": gen4_res,
        }
        print(
            f"[{time.time()-t0:5.1f}s] {model_key:7s} {tname_out:16s} (n={n:2d}, |cos|={mean_cos:.3f}): "
            f"zero={gen4_res['zero']:.3f} mean={gen4_res['mean']:.3f} vs randVec={gen4_res['rand_vec_mean']:.3f} randAt={gen4_res['rand_atoms_mean']:.3f} | "
            f"prot1Mu={gen4_res['prot1_mean']:.3f} vs randVecP1={gen4_res['rand_vec_prot1_mean']:.3f}",
            flush=True,
        )
        del MU
        torch.cuda.empty_cache()

    wall = time.time() - t0
    return {
        "model_key": model_key,
        "model_id": spec["model_id"],
        "band": band,
        "tasks": task_results,
        "wall_s": wall,
        "usd_est": wall / 3600 * H100_USD_PER_HOUR,
    }


if modal is not None:
    app = modal.App("paperA-jabl-lowcos-bench")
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
        .add_local_file(str(DATA_DIR / "lens-eval-multihop.json"), "/root/data/lens-eval-multihop.json")
        .add_local_file(str(DATA_DIR / "probe-swap.json"), "/root/data/probe-swap.json")
    )
    SECRETS = [modal.Secret.from_name("huggingface-secret")]

    @app.function(image=image, gpu="H100", volumes={"/cache": hf_vol, "/results": res_vol}, secrets=SECRETS, timeout=3600, startup_timeout=1200, memory=98304, cpu=8)
    def run_one(model_key: str) -> dict:
        return _run_model(model_key, hf_vol, res_vol)

    @app.local_entrypoint()
    def main(models: str = "qwen27,qwen32,gemma27,gemma12"):
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        mks = [m.strip() for m in models.split(",") if m.strip()]
        calls = [(mk, run_one.spawn(mk)) for mk in mks]
        print("Spawned low-cos benchmark:", [(mk, c.object_id) for mk, c in calls], flush=True)
        for mk, c in calls:
            res = c.get()
            dest = OUT_DIR / f"lowcos_bench_{mk}_jlens.json"
            dest.write_text(json.dumps(res, indent=1))
            print(f"\nSaved {dest} (${res['usd_est']:.2f})", flush=True)
