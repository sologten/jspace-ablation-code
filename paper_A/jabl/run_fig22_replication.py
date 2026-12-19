"""Replication of Figure 22 (Gurnee et al., 2026) across light / medium / heavy layer bands
for Multihop Accuracy (Anthropic 149 unique two-hop prompts, clean-correct) and Pretraining
Text Top-1 Match (150 test passages), decomposing the drop into:
  - `raw_zero`  (Gurnee et al. zero-target)
  - `raw_mean`  (+ cross-fitted position-class mean mu)
  - `prot_zero` (+ output-protection EK=10, removing answer-similarity leakage)
  - `prot_mean` (+ BOTH mean mu and output-protection EK=10)
  - `rand_raw`  (random-direction control at each strength, matching raw_zero norm, 1 seed)
  - `rand_atoms_prot_mean` (fair random-atom control at each strength, 1 seed)

Layer bands match Figure 22's depth fractions on Claude Sonnet 4.5 (96L):
  - light  : ~65%..74% depth (Sonnet 62-71 -> Qwen 64L: 41-47, Gemma 62L: 40-46)
  - medium : ~56%..82% depth (Sonnet 54-79 -> Qwen 64L: 36-52, Gemma 62L: 35-51)
  - heavy  : ~44%..92% depth (Sonnet 42-88 -> Qwen 64L: 28-59, Gemma 62L: 27-57)

Run from workspace root:
  MODAL_CONFIG_PATH="$PWD/modal.toml" "$HOME/.modal_venv/bin/modal" run \
      paper_A/jabl/run_fig22_replication.py --models "qwen27:jlens,qwen32:jlens,gemma27:jlens"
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
POOL_REL = "references/jspace-preference-v1/data/taskpool.json"
OUT_DIR = _HERE.parent / "results"

MODELS = {
    "qwen27": {
        "model_id": "Qwen/Qwen3.6-27B",
        "jlens": (
            "neuronpedia/jacobian-lens",
            "qwen3.6-27b/jlens/Salesforce-wikitext/Qwen3.6-27B_jacobian_lens_n1000.pt",
            ["d2527c3cdbaa60dd4b65cbca1604921f044e989a", "qwen-n1000", "main"],
        ),
        "bands": {
            "light": list(range(41, 48)),
            "medium": list(range(36, 53)),
            "heavy": list(range(28, 60)),
        },
    },
    "qwen32": {
        "model_id": "Qwen/Qwen3-32B",
        "jlens": (
            "neuronpedia/jacobian-lens",
            "qwen3-32b/jlens/Salesforce-wikitext/Qwen3-32B_jacobian_lens.pt",
            ["main"],
        ),
        "bands": {
            "light": list(range(41, 48)),
            "medium": list(range(36, 53)),
            "heavy": list(range(28, 60)),
        },
    },
    "gemma27": {
        "model_id": "google/gemma-3-27b-it",
        "jlens": (
            "neuronpedia/jacobian-lens",
            "gemma-3-27b-it/jlens/Salesforce-wikitext/gemma-3-27b-it_jacobian_lens.pt",
            ["main"],
        ),
        "bands": {
            "light": list(range(40, 47)),
            "medium": list(range(35, 52)),
            "heavy": list(range(27, 58)),
        },
    },
}

K, EK = 10, 10
MODES = ["raw_zero", "raw_mean", "prot_zero", "prot_mean", "rand_raw", "rand_atoms_prot_mean"]
COND_CODE = {m: i + 1 for i, m in enumerate(MODES)}
N_TEXT, TEXT_MAX_TOKENS, TEXT_SEED = 150, 256, 0
H100_USD_PER_HOUR = 4.84


def _cloze_fixed(lm, prompt: str, answer: str) -> tuple[str, int]:
    fed = prompt.rstrip()
    lead = " " if (fed != prompt or (fed and fed[-1].isalnum())) else ""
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


def _class_observer(layer: int, W, acc: dict):
    import torch

    def fn(resid):
        if resid.shape[1] != W.shape[1]:
            return resid
        x = resid.float()
        acc[layer] += torch.einsum("btd,btc->cd", x, W.to(x.device)).double()
        return resid

    return fn


def _orth_against(A, E):
    import torch

    G = E @ E.transpose(1, 2)
    eye = torch.eye(G.shape[-1], device=G.device, dtype=G.dtype)
    rhs = E @ A.transpose(1, 2)
    coef = torch.linalg.solve(G + 1e-6 * eye, rhs)
    A_perp = A - coef.transpose(1, 2) @ E
    norms = A_perp.norm(dim=-1, keepdim=True)
    A_perp = torch.where(norms > 1e-5, A_perp / norms.clamp_min(1e-5), torch.zeros_like(A_perp))
    return A_perp


def _make_edit(ops, layer: int, k: int, mask, exclude, mode: str, mu_l, cls, fo, *, seed: int = 0, stats: dict | None = None, pos_chunk: int = 512):
    import torch
    from jsp import interv

    gen = torch.Generator().manual_seed(seed + 7919 * layer)
    valid_ids = ops.valid.nonzero(as_tuple=False).squeeze(-1)

    def fn(resid):
        if resid.shape[1] != mask.shape[1]:
            return resid
        m = mask.to(resid.device)
        sel = m.nonzero(as_tuple=False)
        if sel.numel() == 0:
            return resid
        h = resid[sel[:, 0], sel[:, 1]].float()
        mu = mu_l.to(resid.device).float()[fo.to(resid.device)[sel[:, 0]], cls.to(resid.device)[sel[:, 0], sel[:, 1]]]
        delta = torch.empty_like(h)
        v_dev = valid_ids.to(resid.device)
        for s in range(0, h.shape[0], pos_chunk):
            hc = h[s : s + pos_chunk]
            mc = mu[s : s + pos_chunk]
            ex = exclude.to(resid.device)[sel[s : s + pos_chunk, 0], sel[s : s + pos_chunk, 1]]
            if mode == "rand_atoms_prot_mean":
                E = ops.atoms(layer, ex.reshape(-1)).reshape(hc.shape[0], ex.shape[1], -1)
                r_idx = torch.randint(0, v_dev.shape[0], (hc.shape[0], k), generator=gen).to(resid.device)
                R = ops.atoms(layer, v_dev[r_idx].reshape(-1)).reshape(hc.shape[0], k, -1)
                d = interv._remove_span(hc - mc, _orth_against(R, E))
            else:
                z = ops.readout(hc, layer)
                z[:, ~ops.valid] = float("-inf")
                z.scatter_(1, ex, float("-inf"))
                ids = z.topk(k, dim=-1).indices
                del z
                A = ops.atoms(layer, ids.reshape(-1)).reshape(hc.shape[0], k, -1)
                if mode == "raw_zero":
                    d = interv._remove_span(hc, A)
                elif mode == "raw_mean":
                    d = interv._remove_span(hc - mc, A)
                elif mode == "rand_raw":
                    d0 = interv._remove_span(hc, A)
                    u = torch.randn(d0.shape, generator=gen).to(resid.device)
                    u = u / u.norm(dim=-1, keepdim=True).clamp_min(1e-8)
                    d = u * d0.norm(dim=-1, keepdim=True)
                elif mode in ("prot_zero", "prot_mean"):
                    E = ops.atoms(layer, ex.reshape(-1)).reshape(hc.shape[0], ex.shape[1], -1)
                    A_perp = _orth_against(A, E)
                    d = interv._remove_span(hc if mode == "prot_zero" else (hc - mc), A_perp)
                else:
                    raise KeyError(mode)
            delta[s : s + pos_chunk] = d
        if stats is not None:
            stats.setdefault(layer, []).append(float((delta.norm(dim=-1) / h.norm(dim=-1)).mean()))
        resid = resid.clone()
        resid[sel[:, 0], sel[:, 1]] -= delta.to(resid.dtype)
        return resid

    return fn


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
                if hasattr(ck, "jacobians") and isinstance(ck.jacobians, dict):
                    J = {int(k): v for k, v in ck.jacobians.items()}
                    d = next(iter(J.values())).shape[0]
                    return jlens.JacobianLens(J, n_prompts=int(getattr(ck, "n_prompts", 0)), d_model=d), rev
                return jlens.JacobianLens.from_pretrained(repo, filename=filename, revision=rev), rev
            except Exception as e:  # noqa: BLE001
                last_err = e
    raise RuntimeError(f"Could not load lens {repo}/{filename}: {last_err}")


def _load_anthropic_items() -> list[dict]:
    mh = json.load(open("/root/data/lens-eval-multihop.json"))["items"]
    ps = json.load(open("/root/data/probe-swap.json"))["items"]
    by_p = {}
    for it in mh:
        by_p[it["prompt"].strip()] = {"id": it["name"], "prompt": it["prompt"], "answer": it["target"]}
    for it in ps:
        k = it["prompt"].strip()
        if k not in by_p:
            by_p[k] = {"id": it["name"], "prompt": it["prompt"], "answer": it["answer"]}
    return list(by_p.values())


def _run_model(model_key: str, lens_kind: str, hf_vol, res_vol) -> dict:
    import numpy as np
    import torch
    from jsp.ctx import token_batches
    from jsp.exps import common as C
    from jsp.exps import stage2 as S2
    from jsp.lens import LensOps
    from jsp.lm import LM

    t_start = time.time()
    spec = MODELS[model_key]
    try:
        hf_vol.reload()
    except Exception:
        pass

    lm = LM(spec["model_id"])
    lens, _ = _load_lens(*spec[lens_kind])
    all_layers = sorted(set(l for b in spec["bands"].values() for l in b))
    ops = LensOps(lm, lens, cache_layers=len(all_layers) + 1)
    avail = set(int(x) for x in ops.layers)
    bands = {s: [l for l in ls if l in avail] for s, ls in spec["bands"].items()}
    heavy_layers = bands["heavy"]
    dev = lm.device
    print(f"[{time.time()-t_start:6.1f}s] Loaded {model_key}:{lens_kind} bands=" + ", ".join(f"{k}:{v[0]}-{v[-1]}({len(v)}L)" for k, v in bands.items()), flush=True)

    # 1. Multihop dataset (Anthropic 149 unique, clean-correct filtered)
    raw_mh = _load_anthropic_items()
    cands = []
    for it in raw_mh:
        fed, tid = _cloze_fixed(lm, it["prompt"], it["answer"])
        cands.append({**it, "fed": fed, "target": tid})
    ok_clean = [False] * len(cands)
    for bidx in token_batches(lm, [c["fed"] for c in cands], max_tokens=12000, max_rows=64):
        b = lm.encode([cands[i]["fed"] for i in bidx])
        pred = lm.next_logits(b)[0].float().argmax(-1).tolist()
        for p, i in zip(pred, bidx):
            ok_clean[i] = (p == cands[i]["target"])
        del b
    mh_items = [c for c, ok in zip(cands, ok_clean) if ok]
    n_mh = len(mh_items)
    mh_prompts = [it["fed"] for it in mh_items]
    mh_tgt = np.array([it["target"] for it in mh_items], dtype=np.int64)

    # 2. Pretraining-like text dataset (150 test passages)
    pool = json.load(open("/root/data/taskpool.json"))["tasks"]
    cand_txt = [i for i, t in enumerate(pool) if t["split"] == "test" and 8 <= (t.get("n_tokens") or 0) <= TEXT_MAX_TOKENS]
    pick = sorted(np.random.default_rng(TEXT_SEED).choice(cand_txt, min(N_TEXT, len(cand_txt)), replace=False).tolist())
    txt_prompts = [pool[i]["text"] for i in pick]
    n_txt = len(txt_prompts)
    print(f"[{time.time()-t_start:6.1f}s] {model_key} multihop clean={n_mh}/{len(cands)}, text={n_txt}", flush=True)

    def eval_stream(name: str, prompts: list[str], tgt: np.ndarray | None, stream_id: int) -> dict:
        n = len(prompts)
        fold = np.arange(n) % 2
        D = lm.d_model
        # Pass 1: cross-fitted position-class means across all layers in heavy band
        acc = {l: torch.zeros(6, D, dtype=torch.float64, device=dev) for l in heavy_layers}
        cnt = torch.zeros(6, dtype=torch.float64, device=dev)
        for idx in token_batches(lm, prompts, max_tokens=12000, max_rows=64):
            b = lm.encode([prompts[i] for i in idx])
            attn = b.attn.bool()
            cls = _position_classes(attn)
            W = _class_onehot(cls, torch.as_tensor(fold[idx], device=dev))
            cnt += W.sum((0, 1)).double()
            lm.run(b, edits=[(l, _class_observer(l, W, acc)) for l in heavy_layers])
            del b
        MU = {l: (s / cnt[:, None]).float().reshape(2, 3, -1) for l, s in acc.items()}
        del acc

        res_by_strength = {s: {m: {"vals": [None] * n, "_rem": 0.0, "_w": 0} for m in MODES} for s in ("light", "medium", "heavy")}
        total_toks = 0
        for bi, bidx in enumerate(token_batches(lm, prompts, max_tokens=12000, max_rows=64)):
            b = lm.encode([prompts[i] for i in bidx])
            attn = b.attn.bool()
            total_toks += int(attn.sum())
            cls = _position_classes(attn)
            fo = torch.as_tensor(1 - fold[bidx], device=dev)
            ex = C.clean_top_tokens(lm, b, EK)
            top0 = ex[..., 0]
            for si, strength in enumerate(("light", "medium", "heavy")):
                bl = bands[strength]
                for mode in MODES:
                    stats: dict = {}
                    sd = S2._jab_seed(0, stream_id * 10 + si, bi, COND_CODE[mode])
                    eds = [(l, _make_edit(ops, l, K, attn, ex, mode, MU[l], cls, fo, seed=sd, stats=stats)) for l in bl]
                    if tgt is None:
                        top = S2._top1_all(lm, b, eds)
                        ag = (((top == top0) & attn).sum(1).float() / attn.sum(1).float()).cpu().numpy()
                        for pos_in_b, i in enumerate(bidx):
                            res_by_strength[strength][mode]["vals"][i] = float(ag[pos_in_b])
                    else:
                        lg = lm.next_logits(b, edits=eds)[0].float()
                        pred = lg.argmax(-1)
                        for pos_in_b, i in enumerate(bidx):
                            res_by_strength[strength][mode]["vals"][i] = int(int(pred[pos_in_b]) == int(tgt[i]))
                    if stats:
                        rem_val = float(np.mean([float(np.mean(v)) for v in stats.values() if v]))
                        res_by_strength[strength][mode]["_rem"] += rem_val * len(bidx)
                        res_by_strength[strength][mode]["_w"] += len(bidx)
            del b, ex, top0
            torch.cuda.empty_cache()

        summary = {}
        for strength in ("light", "medium", "heavy"):
            summary[strength] = {}
            for mode in MODES:
                blk = res_by_strength[strength][mode]
                w = blk.pop("_w")
                r_ = blk.pop("_rem")
                blk["removed"] = (r_ / w) if w else None
                blk["mean"] = float(np.mean(blk["vals"]))
                summary[strength][mode] = blk["mean"]
        del MU
        torch.cuda.empty_cache()
        return {"n": n, "total_tokens": total_toks, "summary": summary, "details": res_by_strength}

    mh_res = eval_stream("multihop", mh_prompts, mh_tgt, stream_id=1)
    txt_res = eval_stream("text", txt_prompts, None, stream_id=2)

    wall = time.time() - t_start
    result = {
        "model_key": model_key,
        "model_id": spec["model_id"],
        "lens_kind": lens_kind,
        "bands": bands,
        "k": K,
        "ek": EK,
        "multihop": mh_res,
        "text": txt_res,
        "wall_s": wall,
        "usd_est": wall / 3600 * H100_USD_PER_HOUR,
    }
    vol_out = Path("/results") / "jabl_fig22_rep" / f"{model_key}_{lens_kind}.json"
    vol_out.parent.mkdir(parents=True, exist_ok=True)
    vol_out.write_text(json.dumps(result, indent=1))
    res_vol.commit()
    print(f"[{wall:6.1f}s] Saved {vol_out} (${result['usd_est']:.2f})", flush=True)
    return result


if modal is not None:
    app = modal.App("paperA-jabl-fig22-rep")
    hf_vol = modal.Volume.from_name("jspace-hf-cache", create_if_missing=True)
    res_vol = modal.Volume.from_name("paperA-results", create_if_missing=True)
    image = (
        modal.Image.debian_slim(python_version="3.11")
        .apt_install("git")
        .pip_install("torch==2.15.0", "transformers==5.23.0", "huggingface_hub", "accelerate", "safetensors", "numpy", "scipy", "scikit-learn", "pyyaml")
        .pip_install("git+https://github.com/anthropics/jacobian-lens.git")
        .env({"HF_HOME": "/cache/hf", "TOKENIZERS_PARALLELISM": "false", "PYTHONPATH": "/root/src"})
        .add_local_dir(str(V1 / "src" / "jsp"), "/root/src/jsp")
        .add_local_file(str(DATA_DIR / "lens-eval-multihop.json"), "/root/data/lens-eval-multihop.json")
        .add_local_file(str(DATA_DIR / "probe-swap.json"), "/root/data/probe-swap.json")
        .add_local_file(str(WS / POOL_REL), "/root/data/taskpool.json")
    )
    SECRETS = [modal.Secret.from_name("huggingface-secret")]

    @app.function(image=image, gpu="H100", volumes={"/cache": hf_vol, "/results": res_vol}, secrets=SECRETS, timeout=3600, startup_timeout=1200, memory=98304, cpu=8)
    def run_one(model_key: str, lens_kind: str = "jlens") -> dict:
        return _run_model(model_key, lens_kind, hf_vol, res_vol)

    @app.local_entrypoint()
    def main(models: str = "qwen27:jlens,qwen32:jlens,gemma27:jlens"):
        specs = [(x.split(":")[0], x.split(":")[1] if ":" in x else "jlens") for x in models.split(",") if x.strip()]
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        calls = [(mk, lk, run_one.spawn(mk, lk)) for mk, lk in specs]
        print("Spawned Fig-22 replication:", [(mk, lk, c.object_id) for mk, lk, c in calls], flush=True)
        for mk, lk, c in calls:
            res = c.get()
            dest = OUT_DIR / f"fig22_rep_{mk}_{lk}.json"
            dest.write_text(json.dumps(res, indent=1))
            print(f"\n================ FIG 22 REPLICATION: {res['model_id']} (MH n={res['multihop']['n']}, PT n={res['text']['n']} / {res['text']['total_tokens']} toks, ${res['usd_est']:.2f}) ================")
            for s in ("light", "medium", "heavy"):
                bl = res["bands"][s]
                mh = res["multihop"]["summary"][s]
                tx = res["text"]["summary"][s]
                print(
                    f"  {s:6s} (L{bl[0]:2d}-{bl[-1]:2d}, {len(bl):2d}L) | "
                    f"MH: raw0={mh['raw_zero']:.3f} rawMu={mh['raw_mean']:.3f} prot0={mh['prot_zero']:.3f} protMu={mh['prot_mean']:.3f} (randRaw={mh['rand_raw']:.3f} randAt={mh['rand_atoms_prot_mean']:.3f}) | "
                    f"PT: raw0={tx['raw_zero']:.3f} rawMu={tx['raw_mean']:.3f} prot0={tx['prot_zero']:.3f} protMu={tx['prot_mean']:.3f} (randRaw={tx['rand_raw']:.3f} randAt={tx['rand_atoms_prot_mean']:.3f})"
                )
