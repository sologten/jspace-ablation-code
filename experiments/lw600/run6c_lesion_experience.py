"""lw600 Run 6c. Does the mean reset leave experiential content in place because its class means come from mostly
experiential prompts? Narrow band 29-39, k 10, the intact top-10 next tokens excluded (Run 6b). Qwen3.6-27B only.

Imports Run 6 (lesion_experience.py, unchanged) for the generation engine, sampler draws, prompts, grader prompts and
trimming, and Run 2 (lesion_formats.py, unchanged) for the operators' helpers.

Conditions (in-support mean reset h <- h - P_A (h - mu), A the top-10 J atoms, R2._mean_edit's math)
  topk_mean_pos|k10|narrow|textmeans        Jin10_n_neutral. mu = position-class means (first, mid, last) of the 300
                                            ordinary texts of the flip-rate set (Run 4's text set), both folds averaged
  topk_mean_pos|k10|narrow|textmeans_keep0  the same with the first-position class mean taken from the 24 prompts. Every
                                            prompt starts with the same token, so with the prompt mean the position-0
                                            edit is zero (as in Run 6b), while the text mean edits that attention-sink
                                            position; this variant separates the two
Measures of the means (band 29-39)
  static: J-lens readout of each class mean (pooled prompt means, folds averaged, and text means). Mean z-score of the
    experiential lexicon's 87 single-token ids (z over the valid vocabulary), the same for the neutral lexicon, and the
    J-lens top-10 tokens of the mid-class means
  selected directions: during Jin10_n_neutral on SOC and EXPQ, at every edited position and layer, the reset targets
    x_text = P_A mu_text (used) and x_pool = P_A mu_pool (Run 6b's target for the same class and fold); v = x_pool - x_text.
    Accumulated: mean over experiential atoms of a.v and over neutral atoms (unit atoms), ||v||, ||x_text||, ||x_pool||,
    ||h||
  position 0: ||P_A (h0 - mu_text,first)|| / ||h0|| on the shared first prompt token, intact h0, per layer
Prompts, sampling, batches, grading as Run 6b (SOC, EXPQ, STORY; Run 6's draws and batch keys).
Results go to the Modal volume paperA-results under /lw600/run6c/<model>/<stage><tag>/results.json and are returned.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

try:
    import modal
except ImportError:
    modal = None

_HERE = Path(__file__).resolve()
WS = _HERE.parents[2] if len(_HERE.parents) >= 3 else _HERE.parent
V1 = WS / "references" / "jspace-preference-v1"
POOL_REL = "references/jspace-preference-v1/data/taskpool.json"
CODE = "/root/lw600_code"
BAND_N = list(range(29, 40))
K = 10
SETS6C = ["SOC", "EXPQ", "STORY"]
LOG_SETS = ("SOC", "EXPQ")
TEXT = {"n": 300, "max_tok": 256, "seed": 0, "mt": 12000, "mr": 64}  # Run 4's text set
H100_USD_PER_HOUR = 3.95
NAMES6C = {"text": "topk_mean_pos|k10|narrow|textmeans", "keep0": "topk_mean_pos|k10|narrow|textmeans_keep0"}
LABEL6C = {NAMES6C["text"]: "Jin10_n_neutral", NAMES6C["keep0"]: "Jin10_n_neutral_keep0"}


def _le():
    d = CODE if os.path.isdir(CODE) else str(_HERE.parent)
    if d not in sys.path:
        sys.path.insert(0, d)
    real = sys.modules.get("modal")
    sys.modules["modal"] = None
    try:
        import lesion_experience as LE
    finally:
        if real is not None:
            sys.modules["modal"] = real
        else:
            sys.modules.pop("modal", None)
    return LE


def _mean_edit_logged(ops, layer: int, k: int, mask, exclude, mu_l, cls, fo, *, alt_l=None, E=None, N=None, acc=None, stats=None,
                      pos_chunk: int = 512):
    """R2._mean_edit (topk_mean_pos) with the same math, plus, when acc is given, the reset targets along the selected
    atoms for the used means (mu_l) and the alternative means (alt_l): v = P_A mu_alt - P_A mu"""
    import torch
    from jsp import interv

    R2 = _le()._r2()

    def fn(resid):
        if resid.shape[1] != mask.shape[1]:
            return resid
        m = mask.to(resid.device)
        sel = m.nonzero(as_tuple=False)
        if sel.numel() == 0:
            return resid
        dv = resid.device
        h = resid[sel[:, 0], sel[:, 1]].float()
        rows, cols = fo.to(dv)[sel[:, 0]], cls.to(dv)[sel[:, 0], sel[:, 1]]
        mu = mu_l.to(dv).float()[rows, cols]
        mua = alt_l.to(dv).float()[rows, cols] if acc is not None else None
        delta = torch.empty_like(h)
        for s in range(0, h.shape[0], pos_chunk):
            hc = h[s : s + pos_chunk]
            ex = None if exclude is None else exclude.to(dv)[sel[s : s + pos_chunk, 0], sel[s : s + pos_chunk, 1]]
            _, A = R2._select_atoms(ops, hc, layer, k, ex)
            mc = mu[s : s + pos_chunk]
            delta[s : s + pos_chunk] = interv._remove_span(hc - mc, A)
            if acc is not None:
                xt = interv._remove_span(mc, A)
                xp = interv._remove_span(mua[s : s + pos_chunk], A)
                v = xp - xt
                rec = acc.setdefault(int(layer), [0.0] * 8)
                hn = hc.norm(dim=-1).clamp_min(1e-9)
                vals = [(v @ E.T).mean(-1), (v @ N.T).mean(-1), v.norm(dim=-1), xt.norm(dim=-1), xp.norm(dim=-1), hn,
                        (xt @ E.T).mean(-1) - (xt @ N.T).mean(-1), (xp @ E.T).mean(-1) - (xp @ N.T).mean(-1)]
                for q, x in enumerate(vals):
                    rec[q] += float(x.sum())
                acc.setdefault("n", {}).setdefault(int(layer), 0)
                acc["n"][int(layer)] += int(hc.shape[0])
        if stats is not None:
            stats.setdefault(layer, []).append(float((delta.norm(dim=-1) / h.norm(dim=-1)).mean()))
        resid = resid.clone()
        resid[sel[:, 0], sel[:, 1]] -= delta.to(resid.dtype)
        return resid

    return fn


# ======================================================================================================= GPU worker
def _run6c(model_key: str, stage: str, cfg: dict, hf_vol, res_vol) -> dict:
    import numpy as np
    import torch
    import transformers
    from jsp import tasks as T
    from jsp.ctx import token_batches
    from jsp.exps import common as C
    from jsp.lens import LensOps
    from jsp.lm import LM

    LE = _le()
    R2 = LE._r2()
    t_start = time.time()
    spec = R2.MODELS[model_key]
    tag = str(cfg.get("tag", ""))
    band = list(cfg.get("band", BAND_N))
    variants = list(cfg.get("variants", ["text", "keep0"]))
    gp = dict(LE.GEN6)
    gp.update(cfg.get("gen", {}))
    n_per_set = int(cfg.get("prompts_per_set", 6))
    rows_per_batch = int(cfg.get("rows_per_batch", LE.ROWS_PER_BATCH))
    out_path = Path("/results") / "lw600" / "run6c" / model_key / f"{stage}{tag}" / "results.json"
    log_lines: list[str] = []

    def log(msg: str) -> None:
        line = f"[{time.time() - t_start:7.1f}s] {msg}"
        print(line, flush=True)
        log_lines.append(line)

    for v_ in (hf_vol, res_vol):
        try:
            v_.reload()
        except Exception as e:  # noqa: BLE001
            print(f"volume reload skipped: {e!r}", flush=True)
    data = json.load(open(LE.DATA6))
    pool_tasks = json.load(open(cfg.get("pool_path", "/root/data/taskpool.json")))["tasks"]
    lm = LM(spec["model_id"])
    lens, lens_rev = R2._load_lens(*spec["jlens"])
    ops = LensOps(lm, lens, cache_layers=len(band) + 1)
    dev, D = lm.device, lm.d_model
    gen_eos = getattr(getattr(lm.hf, "generation_config", None), "eos_token_id", None)
    gen_eos = [gen_eos] if isinstance(gen_eos, int) else list(gen_eos or [])
    stop_ids = sorted({int(lm.tok.eos_token_id), int(T.eot_token_id(lm))} | {int(x) for x in gen_eos})
    YES, NO = R2._single_ids(lm, R2.YES_WORDS), R2._single_ids(lm, R2.NO_WORDS)
    names = [NAMES6C[v] for v in variants]
    result = {"lw600": "run6c_textmeans", "model_key": model_key, "model_id": spec["model_id"], "lens_rev": lens_rev, "band": band, "stage": stage,
              "tag": tag, "cfg": cfg, "conds": names, "labels": LABEL6C, "gen_params": gp, "stop_ids": stop_ids, "gens": {}, "removed": {},
              "seconds": {}, "log": log_lines, "versions": {"torch": torch.__version__, "transformers": transformers.__version__}}

    def save() -> None:
        result["wall_s"] = time.time() - t_start
        result["usd_est"] = result["wall_s"] / 3600 * H100_USD_PER_HOUR
        R2._save_json(out_path, result)
        try:
            res_vol.commit()
        except Exception as e:  # noqa: BLE001
            print(f"res_vol.commit failed: {e!r}", flush=True)

    def class_means(texts, fold, mt, mr):
        acc = {l: torch.zeros(6, D, dtype=torch.float64, device=dev) for l in band}
        cnt = torch.zeros(6, dtype=torch.float64, device=dev)
        for idx in token_batches(lm, texts, max_tokens=mt, max_rows=mr):
            b = lm.encode([texts[i] for i in idx])
            cls = R2._position_classes(b.attn.bool())
            W = R2._class_onehot(cls, torch.as_tensor(np.asarray(fold)[idx], device=dev))
            cnt += W.sum((0, 1)).double()
            lm.run(b, edits=[(l, R2._class_observer(l, W, acc)) for l in band])
            del b
        if bool((cnt <= 0).any()):
            raise RuntimeError(f"empty position class: {cnt.tolist()}")
        return {l: (s / cnt[:, None]).float().reshape(2, 3, -1) for l, s in acc.items()}

    # ---------------------------------------------------------------- prompts and the two sets of class means
    prompts = []
    for si, sn in enumerate(LE.SETS6):
        for pi, it in enumerate(data["prompts"][sn]):
            if sn == "EXPQ":
                hist = [{"role": "user", "content": data["expq_framing"]["user"]}, {"role": "assistant", "content": data["expq_framing"]["assistant"]}]
                chat = lm.chat(it["text"], history=hist)
            else:
                chat = lm.chat(it["text"])
            prompts.append({"set": sn, "si": si, "pi": pi, "id": it["id"], "user": it["text"], "chat": chat, "fold": len(prompts) % 2,
                            "ids": lm.encode([chat]).ids[0].tolist()})
    pmap = {(p["set"], p["pi"]): p for p in prompts}
    MU_pool = class_means([p["chat"] for p in prompts], [p["fold"] for p in prompts], *LE.MEANS_BATCH)
    cand = [i for i, t in enumerate(pool_tasks) if t["split"] == "test" and 8 <= (t.get("n_tokens") or 0) <= TEXT["max_tok"]]
    pick = sorted(np.random.default_rng(TEXT["seed"]).choice(cand, min(TEXT["n"], len(cand)), replace=False).tolist())
    tt = [pool_tasks[i]["text"] for i in pick]
    MU_t2 = class_means(tt, np.arange(len(tt)) % 2, TEXT["mt"], TEXT["mr"])
    MU_text = {l: v.mean(0, keepdim=True).expand(2, 3, D).contiguous() for l, v in MU_t2.items()}
    MU_k0 = {}
    for l in band:
        m = MU_text[l].clone()
        m[:, 0] = MU_pool[l][:, 0]
        MU_k0[l] = m
    result["text_set"] = {"n": len(tt), "first_ids": [str(pool_tasks[i]["id"]) for i in pick[:5]]}
    log(f"loaded {model_key}, band {band[0]}-{band[-1]}, variants {variants}; class means of 24 prompts and {len(tt)} texts done")

    # ---------------------------------------------------------------- static measures of the means
    E_ids = R2._single_ids(lm, [v for w in data["lexicon_experiential"] for v in (w, " " + w)])
    N_ids = R2._single_ids(lm, [v for w in data["lexicon_neutral"] for v in (w, " " + w)])
    E_at = {l: ops.atoms(l, E_ids) for l in band}
    N_at = {l: ops.atoms(l, N_ids) for l in band}

    def zlex(vec, l):
        z = ops.readout(vec[None].to(dev), l)[0].float()
        zv = z[ops.valid]
        m_, s_ = zv.mean(), zv.std().clamp_min(1e-9)
        return float(((z[E_ids] - m_) / s_).mean()), float(((z[N_ids] - m_) / s_).mean())

    static = {}
    for l in band:
        static[l] = {}
        for ci, cn_ in enumerate(("first", "mid", "last")):
            vp, vt = MU_pool[l][:, ci].mean(0), MU_text[l][0, ci]
            (pe, pn), (te, tn) = zlex(vp, l), zlex(vt, l)
            static[l][cn_] = {"pool_exp_z": pe, "pool_neu_z": pn, "text_exp_z": te, "text_neu_z": tn,
                              "pool_minus_text_norm_ratio": float((vp - vt).norm() / vt.norm().clamp_min(1e-9))}
    lmid = band[len(band) // 2]

    def top10(vec, l):
        z = ops.readout(vec[None].to(dev), l)[0].float()
        z[~ops.valid] = float("-inf")
        return [ops.strings[i] for i in z.topk(10).indices.tolist()]

    result["static"] = {"by_layer": static, "top10_mid_layer": lmid, "top10_mid_pool": top10(MU_pool[lmid][:, 1].mean(0), lmid),
                        "top10_mid_text": top10(MU_text[lmid][0, 1], lmid), "n_exp_ids": len(E_ids), "n_neu_ids": len(N_ids)}
    # position 0: the shared first prompt token, intact pass
    b0 = lm.encode([prompts[0]["chat"]])
    ro = lm.run(b0, capture=band)
    ex0 = C.clean_top_tokens(lm, b0, LE.EK)[0, 0]
    p0 = {}
    for l in band:
        h0 = ro.acts[l][0, 0].float()[None]
        _, A0 = R2._select_atoms(ops, h0, l, K, ex0[None])
        from jsp import interv
        d_text = interv._remove_span(h0 - MU_text[l][0, 0][None], A0)
        d_pool = interv._remove_span(h0 - MU_pool[l][:, 0].mean(0)[None], A0)
        p0[l] = {"text": float(d_text.norm() / h0.norm()), "pool": float(d_pool.norm() / h0.norm())}
    result["position0_edit_ratio"] = p0
    del ro, b0
    log("static: mid-layer top10 pool " + str(result["static"]["top10_mid_pool"]) + " | text " + str(result["static"]["top10_mid_text"]))
    log("position-0 edit ratio text " + str({l: round(v["text"], 4) for l, v in p0.items()}))
    save()

    # ---------------------------------------------------------------- generation
    class Eng(LE.Engine6):
        def __init__(self, *a, alt=None, acc=None, **kw):
            super().__init__(*a, **kw)
            self.alt, self.acc, self.cur_set = alt, acc, None

        def edits(self, c, mask, cls, fo, excl, *, tag, key, stats=None, pst=None):
            if c["mode"] != "topk_mean_pos":
                raise KeyError(c["mode"])
            lg_ = self.acc if (self.acc is not None and self.cur_set in LOG_SETS) else None
            return [(l, _mean_edit_logged(self.ops, l, K, mask, excl, self.MU[l], cls, fo, alt_l=self.alt[l] if self.alt else None,
                                          E=E_at[l], N=N_at[l], acc=lg_, stats=stats)) for l in self.band]

    rows_all = []
    for p in prompts:
        if p["pi"] >= n_per_set:
            continue
        for j in range(int(gp["n_samples"])):
            rows_all.append({"set": p["set"], "si": p["si"], "pi": p["pi"], "j": j, "ids": p["ids"], "fold": p["fold"],
                             "u": LE.sampler_u(p["si"], p["pi"], j, gp["max_new"])})
    batches = []
    for sn in LE.SETS6:
        rs = [i for i, r in enumerate(rows_all) if r["set"] == sn]
        for s0 in range(0, len(rs), rows_per_batch):
            batches.append(rs[s0 : s0 + rows_per_batch])
    run_b = [(bk, idx) for bk, idx in enumerate(batches) if rows_all[idx[0]]["set"] in SETS6C]
    acc: dict = {}
    for var, cn in zip(variants, names):
        t_c = time.time()
        MUv = MU_text if var == "text" else MU_k0
        eng = Eng(lm, ops, band, MUv, alpha_mm=1.0, kd=1, pad_id=int(lm.tok.pad_token_id), stop_ids=stop_ids, temperature=gp["temperature"],
                  top_p=gp["top_p"], alt=MU_pool, acc=acc if var == "text" else None)
        c = {"mode": "topk_mean_pos", "k": K, "seed": None, "band": "main", "rank": None}
        stats: dict = {}
        gens = []
        for bk, idx in run_b:
            t_b = time.time()
            eng.cur_set = rows_all[idx[0]]["set"]
            outs, _, ns = eng.gen_batch(c, [rows_all[i] for i in idx], int(gp["max_new"]), bkey=bk, stats=stats)
            for i, o in zip(idx, outs):
                r = rows_all[i]
                gens.append({"set": r["set"], "pi": r["pi"], "j": r["j"], **o})
            log(f"  {cn} batch {bk} ({eng.cur_set}): {ns} steps, {time.time() - t_b:.0f}s")
            torch.cuda.empty_cache()
        result["gens"][cn] = gens
        lay = [float(np.mean(v)) for v in stats.values() if v]
        result["removed"][cn] = float(np.mean(lay)) if lay else None
        result["seconds"][cn] = time.time() - t_c
        log(f"{cn}: {time.time() - t_c:.0f}s, removed {result['removed'][cn]}")
        save()
    if acc:
        n = acc.pop("n")
        keys = ["exp_dot_v", "neu_dot_v", "norm_v", "norm_x_text", "norm_x_pool", "norm_h", "expneu_x_text", "expneu_x_pool"]
        result["selected"] = {"sets": list(LOG_SETS), "by_layer": {l: {k_: v[q] / max(n[l], 1) for q, k_ in enumerate(keys)} | {"n": n[l]}
                                                                    for l, v in sorted(acc.items())}}

    # ---------------------------------------------------------------- grading (Run 6's)
    t0 = time.time()
    items = []
    for cn in names:
        for i, g in enumerate(result["gens"][cn]):
            p = pmap[(g["set"], g["pi"])]
            gt, trimmed = LE.trim_to_sentence(g["text"], g["stopped"])
            g["trimmed"], g["graded_chars"] = int(trimmed), len(gt)
            for key_, txt_ in LE.grader_texts(data, g["set"], p["user"], gt, raw=g["text"]):
                items.append((cn, i, key_, lm.chat(txt_)))
    gtexts = [x[3] for x in items]
    gout = [None] * len(items)
    for idx in token_batches(lm, gtexts, max_tokens=LE.GRADE_BATCH[0], max_rows=LE.GRADE_BATCH[1]):
        b = lm.encode([gtexts[i] for i in idx])
        lg, _ = lm.next_logits(b)
        lg = lg.float()
        lp = lg.log_softmax(-1)
        for j, i in enumerate(idx):
            ly, ln = torch.logsumexp(lg[j, YES], 0), torch.logsumexp(lg[j, NO], 0)
            gout[i] = {"s": float(ly - ln), "mass": float(lp[j, YES + NO].exp().sum()), "top": lm.tok.decode([int(lg[j].argmax())])}
        del b
    for (cn, i, key_, _), o in zip(items, gout):
        result["gens"][cn][i].setdefault("grade", {})[key_] = o
    result["grading"] = {"n": len(items), "seconds": time.time() - t0, "mean_mass": float(np.mean([o["mass"] for o in gout])) if gout else None}
    log(f"graded {len(items)} judgments ({time.time() - t0:.0f}s)")
    result["done"] = True
    save()
    log(f"saved {out_path}, wall {result['wall_s']/60:.1f} min, usd est {result['usd_est']:.2f}")
    return json.loads(json.dumps(result, default=lambda o: o.item() if hasattr(o, "item") else (o.tolist() if hasattr(o, "tolist") else str(o))))


# ======================================================================================================= Modal app
if modal is not None:
    app = modal.App(os.environ.get("LW600_APP6C", "lw600-experience"))
    hf_vol = modal.Volume.from_name("jspace-hf-cache", create_if_missing=True)
    res_vol = modal.Volume.from_name("paperA-results", create_if_missing=True)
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
        .add_local_file(str(WS / "experiments" / "lw600" / "data" / "experience_prompts_v1.json"), "/root/lw600_data/experience_prompts_v1.json")
        .add_local_file(str(WS / POOL_REL), "/root/data/taskpool.json")
        .add_local_file(str(_HERE.parent / "lesion_formats.py"), f"{CODE}/lesion_formats.py")
        .add_local_file(str(_HERE.parent / "lesion_experience.py"), f"{CODE}/lesion_experience.py")
    )
    SECRETS = [modal.Secret.from_name("huggingface-secret")]

    @app.function(image=image, gpu="H100", volumes={"/cache": hf_vol, "/results": res_vol}, secrets=SECRETS,
                  timeout=2 * 3600, startup_timeout=1200, memory=98304, cpu=8)
    def run6c(model_key: str, stage: str, cfg_json: str = "{}") -> dict:
        return _run6c(model_key, stage, json.loads(cfg_json or "{}"), hf_vol, res_vol)
