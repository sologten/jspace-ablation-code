"""lw600 Run 34d: Run 32c's own-form edit (the intermediate's own J-lens directions) on the paper's items. Qwen3.6-27B, Gurnee et al.'s J-lens.
One container: app lw600-r34d, function run34d. Pre-registration: LW600_prereg_run34d.md (binding).

Run 34's harness: experiments/lw600/run34_probe.py is copied into the image and imported (Modal hidden), and its _run34 runs with module
attributes replaced before the call:
  make_edit34 -> make_edit34d: Run 34b's make_edit34b copied line for line plus the own-form branch (ops ownb_mean, ownb_zero, uownb_mean,
      uownb_zero): no top-10 selection; at every real position and band layer d = _remove_span(h - mu, E) (mean target, mu Run 34's
      cross-fitted position-class mean, as L0 mean uses it) or _remove_span(h, E) (zero target), E the unit J vectors of the own single-token
      forms of the row's intermediate (OWNB) or of its wrong-item partner's intermediate (uOWNB) at that layer; rows without forms are not
      edited. The control is rescaled at every position and layer to the norm the real edit (same target, same band, same stream, run just
      before it on the same batches) removed at that position and layer (Run 29b's -eq rule; factors logged); rank of S logged per item and
      layer.
  build_sets -> adds "OWNB" (the item's own intermediate forms: Run 34's B forms, the seed of B30, no neighbours) and "uOWNB" (the partner's:
      Run 34's wrong-item rule, partner = P[(pos + s) mod |P|] over the kept items with forms, s the first shift from |P|/2 with every pair
      differing in answer and intermediates and having disjoint answer and intermediate forms); SPARE_ARMS gains both, so run_cond builds E
  op_of -> op_of34d; OP_CODE gains the four ops; BANDS gains B24-39, B40-59, B24-59 (RANK_L too: first / middle / last)
  rank_observer (clean pass only) also reads the J-lens top 10 (valid vocabulary, nothing excluded) at every real position at layers 24-59 and
      records per row whether a form of the intermediate is among them at any position and at the final position (rank_clean Bhit_any /
      Bhit_fin: 2 = yes, 1 = no, None = no forms)
Arms per band (B24-59, B24-39, B40-59) and stream (two-hop, one-step): OWNB mean (primary), uOWNB mean, OWNB zero, uOWNB zero. Anchors: L0 zero,
L0 mean, rand_raw on HEAVY (28-59), both streams (Run 34's arms and seeds). Order: B24-59 mean (two, one), B24-59 zero, B24-39, B40-59, anchors.
After _run34 returns, the control's rescaling factors (median, 5th / 95th percentile, share above 10), the rank of S per item and layer and the
side logs are added to the returned dict and written to facts34d.json. Results: /lw600/run34/qwen27/run_34d/ on the volume paperA-results.
"""
from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path

try:
    import modal
except ImportError:
    modal = None

_HERE = Path(__file__).resolve()
WS = _HERE.parents[2] if len(_HERE.parents) >= 3 else _HERE.parent
V1 = WS / "references" / "jspace-preference-v1"
CODE = "/root/lw600_code"


def _import_p34():
    p = f"{CODE}/run34_probe.py" if os.path.exists(f"{CODE}/run34_probe.py") else str(_HERE.parent / "run34_probe.py")
    real = sys.modules.get("modal")
    sys.modules["modal"] = None
    try:
        spec = importlib.util.spec_from_file_location("run34_probe_imp34d", p)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    finally:
        if real is not None:
            sys.modules["modal"] = real
        else:
            sys.modules.pop("modal", None)
    return mod


P34 = _import_p34()
_ORIG_OP_OF = P34.op_of
_ORIG_RANK_OBS = P34.rank_observer
_ORIG_BUILD_SETS = P34.build_sets
NEW_BANDS = {"B24-39": list(range(24, 40)), "B40-59": list(range(40, 60)), "B24-59": list(range(24, 60))}
CODES34D = {"ownb_mean": 20, "uownb_mean": 21, "ownb_zero": 22, "uownb_zero": 23}
HIT_L = list(range(24, 60))
CUR: dict = {"side": None, "store": {}, "store_tag": None, "srank": {}, "srank_done": {}}
SIDE: list = []


def op_of34d(arm: str, target: str) -> str:
    CUR["side"] = {}
    SIDE.append({"arm": arm, "target": target, "side": CUR["side"]})
    if arm == "OWNB":
        CUR["store"] = {}
        CUR["store_tag"] = target
        return f"ownb_{target}"
    if arm == "uOWNB":
        if CUR["store_tag"] != target or not CUR["store"]:
            raise RuntimeError("uOWNB must run right after OWNB with the same target")
        return f"uownb_{target}"
    return _ORIG_OP_OF(arm, target)


def build_sets34d(n_items, Aforms, Bforms, nnA, nnB, partner):
    out = _ORIG_BUILD_SETS(n_items, Aforms, Bforms, nnA, nnB, partner)
    out["OWNB"] = [sorted(Bforms[i]) for i in range(n_items)]
    out["uOWNB"] = [sorted(Bforms[partner[i]]) if partner[i] is not None else [] for i in range(n_items)]
    return out


def rank_observer34d(ops, layer: int, rank: dict):
    base = _ORIG_RANK_OBS(ops, layer, rank)

    def fn(resid):
        out = base(resid)
        if layer in HIT_L:
            import torch

            B, T = resid.shape[0], resid.shape[1]
            last = rank["last"].to(resid.device)
            FB = rank["forms"]["B"].to(resid.device)
            pos = torch.arange(T, device=resid.device)[None, :].expand(B, T)
            real = pos <= last[:, None]
            sel = real.nonzero(as_tuple=False)
            hit_any = torch.zeros(B, dtype=torch.long, device=resid.device)
            hit_fin = torch.zeros(B, dtype=torch.long, device=resid.device)
            for s in range(0, sel.shape[0], 512):
                ss = sel[s : s + 512]
                z = ops.readout(resid[ss[:, 0], ss[:, 1]].float(), layer)
                z[:, ~ops.valid] = float("-inf")
                ids = z.topk(10, dim=-1).indices
                del z
                hit = (ids[:, :, None] == FB[ss[:, 0]][:, None, :]).any(-1).any(-1)
                hit_any.index_add_(0, ss[:, 0], hit.long())
                hit_fin.index_add_(0, ss[:, 0], (hit & (ss[:, 1] == last[ss[:, 0]])).long())
            hasf = (FB >= 0).any(1)
            rank["out"][("Bhit_any", layer)] = torch.where(hasf, 1 + (hit_any > 0).long(), torch.zeros_like(hit_any)).cpu()
            rank["out"][("Bhit_fin", layer)] = torch.where(hasf, 1 + (hit_fin > 0).long(), torch.zeros_like(hit_fin)).cpu()
        return out

    return fn


def run_order34d() -> list:
    out = []
    for band in ("B24-59", "B24-39", "B40-59"):
        for tgt in ("mean", "zero"):
            for stream in ("two", "one"):
                out += [P34.cond_name(stream, band, "OWNB", tgt), P34.cond_name(stream, band, "uOWNB", tgt)]
    for stream in ("two", "one"):
        out += [P34.cond_name(stream, "HEAVY", a, t) for a, t in (("L0", "zero"), ("L0", "mean"), ("rand_raw", "zero"))]
    return out


def make_edit34d(ops, layer: int, k: int, mask, exclude, op: str, mu_l, cls, fo, *, seed: int = 0, stats: dict | None = None, spare=None,
                forms: dict | None = None, rank: dict | None = None, orth_against=None, pos_chunk: int = 512):
    """the old _make_edit for raw_zero / raw_mean / rand_raw (same arithmetic and random draws), plus rand_mean, sparing and logging.
    spare: (E_rows [B, m, D], has_rows [B]) or None. forms: {"A": [B, f] long, "B": [B, f] long} padded with -1 (selection log).
    rank: {"layers": set, "last": [B] long, "forms": {...}, "out": dict} (best lens rank of the forms at the final position after the edit)."""
    import torch
    from jsp import interv

    gen = torch.Generator().manual_seed(seed + 7919 * layer)
    own = op.startswith(("ownb_", "uownb_"))  # Run 34d's arms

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
        for s in range(0, h.shape[0], pos_chunk):
            hc = h[s : s + pos_chunk]
            mc = mu[s : s + pos_chunk]
            rows = sel[s : s + pos_chunk, 0]
            ex = exclude.to(resid.device)[sel[s : s + pos_chunk, 0], sel[s : s + pos_chunk, 1]]
            if own:  # Run 34d: P_S (h - mu) or P_S h, S the own-form J vectors of the row's item (OWNB) or of its partner's (uOWNB); no selection
                x_ = (hc - mc) if op.endswith("_mean") else hc
                d = interv._remove_span(x_, spare[0][rows])
                delta[s : s + pos_chunk] = torch.where(spare[1][rows][:, None], d, torch.zeros_like(d))
                continue
            z = ops.readout(hc, layer)
            z[:, ~ops.valid] = float("-inf")
            z.scatter_(1, ex, float("-inf"))
            ids = z.topk(k, dim=-1).indices
            del z
            A = ops.atoms(layer, ids.reshape(-1)).reshape(hc.shape[0], k, -1)
            if spare is not None:
                A = P34.spare_A(A, spare[0][rows], spare[1][rows], orth_against)
            if op == "raw_zero":
                d = interv._remove_span(hc, A)
            elif op == "raw_mean":
                d = interv._remove_span(hc - mc, A)
            elif op == "shift":  # Run 34b: only the class mean's projection onto the span of the same 10 vectors
                d = interv._remove_span(mc, A)
            elif op in ("rand_raw", "rand_mean"):
                d0 = interv._remove_span(hc if op == "rand_raw" else (hc - mc), A)
                u = torch.randn(d0.shape, generator=gen).to(resid.device)
                u = u / u.norm(dim=-1, keepdim=True).clamp_min(1e-8)
                d = u * d0.norm(dim=-1, keepdim=True)
            else:
                raise KeyError(op)
            delta[s : s + pos_chunk] = d
            if forms is not None and stats is not None:
                for key, F in forms.items():
                    hit = (ids[:, :, None] == F[rows][:, None, :]).any(-1).any(-1)
                    stats["sel"][key][layer].index_add_(0, rows, hit.long())
                    if "selfin" in stats:  # the same at the final position only
                        islast = sel[s : s + pos_chunk, 1] == stats["last"].to(resid.device)[rows]
                        stats["selfin"][key][layer].index_add_(0, rows, (hit & islast).long())
        if own:
            key = (id(mask), layer)
            nd = delta.norm(dim=-1)
            if op.startswith("ownb"):  # the real edit: keep its norm at every position for the control, log the rank of S per item
                CUR["store"][key] = nd.detach().clone()
                if forms is not None and layer not in CUR["srank_done"].setdefault(id(mask), set()):
                    CUR["srank_done"][id(mask)].add(layer)
                    E_, has_, FB = spare[0], spare[1], forms["B"]
                    for r_ in range(E_.shape[0]):
                        if bool(has_[r_]):
                            k_ = tuple(int(t) for t in FB[r_].tolist() if t >= 0)
                            CUR["srank"][(layer, k_)] = int(torch.linalg.matrix_rank(E_[r_].double()))
            else:  # the control: rescaled at every position to the real edit's norm there (the real edit ran just before, same batch)
                r_ = CUR["store"][key].to(nd.device)
                if r_.shape != nd.shape:
                    raise RuntimeError(f"control and real edit disagree on positions at layer {layer}")
                f_ = torch.where(nd > 1e-12, r_ / nd.clamp_min(1e-12), torch.zeros_like(nd))
                delta = delta * f_[:, None]
                ok_ = nd > 1e-12
                CUR["side"].setdefault("fac", []).append(f_[ok_].float().cpu())
                CUR["side"]["n_zero_ctrl"] = CUR["side"].get("n_zero_ctrl", 0) + int(((~ok_) & (r_ > 0)).sum())
        if stats is not None:
            ratio = delta.norm(dim=-1) / h.norm(dim=-1)
            stats["old"].setdefault(layer, []).append(float(ratio.mean()))
            stats["sum"][layer] = stats["sum"].get(layer, 0.0) + float(ratio.sum())
            stats["cnt"][layer] = stats["cnt"].get(layer, 0) + int(ratio.shape[0])
        resid = resid.clone()
        resid[sel[:, 0], sel[:, 1]] -= delta.to(resid.dtype)
        if rank is not None and layer in rank["layers"]:
            P34.rank_forms(ops, layer, resid, rank)
        return resid

    return fn


def install() -> None:
    P34.make_edit34 = make_edit34d
    P34.op_of = op_of34d
    P34.rank_observer = rank_observer34d
    P34.build_sets = build_sets34d
    P34.SPARE_ARMS = tuple(P34.SPARE_ARMS) + ("OWNB", "uOWNB")
    P34.OP_CODE.update(CODES34D)
    P34.BANDS.update(NEW_BANDS)
    P34.BAND_CODE.update({"B24-39": 6, "B40-59": 7, "B24-59": 8})  # seed codes (the own-form arms draw no random numbers)
    for b, ls in NEW_BANDS.items():
        P34.RANK_L[b] = [ls[0], ls[len(ls) // 2], ls[-1]]
    P34.RANK_L["CLEANHIT"] = list(HIT_L)  # only widens the clean pass's observer layers (no condition uses this band)


def _quant(x, q):
    import torch

    return float(torch.quantile(x, q)) if x.numel() <= 16_000_000 else float(torch.quantile(x[torch.randperm(x.numel())[:16_000_000]], q))


def _run34d(model_key: str, stage: str, cfg: dict, hf_vol, res_vol) -> dict:
    import torch

    install()
    SIDE.clear()
    CUR.update({"side": None, "store": {}, "store_tag": None, "srank": {}, "srank_done": {}})
    cfg = dict(cfg)
    cfg.setdefault("conds", run_order34d())
    r = P34._run34(model_key, stage, cfg, hf_vol, res_vol)
    facts: dict = {"lw600_run": "run34d"}
    executed = [c for c in r["order"] if c in r["conds"] or c in (r.get("errors") or {})]
    resc = {}
    for c, e in zip(executed, SIDE):
        _, _, arm, tgt = c.split("|")
        if (arm, tgt) != (e["arm"], e["target"]):
            facts["side_mismatch"] = [c, e["arm"], e["target"]]
            break
        fac = e["side"].get("fac")
        if fac:
            x = torch.cat(fac).double()
            resc[c] = {"n": int(x.numel()), "median": _quant(x, 0.5), "p05": _quant(x, 0.05), "p95": _quant(x, 0.95), "share_gt10": float((x > 10).double().mean()),
                       "max": float(x.max()), "n_zero_ctrl_with_real": int(e["side"].get("n_zero_ctrl", 0))}
    facts["rescale"] = resc
    srank: dict = {}
    for it in r["items"]:
        k_ = tuple(it["B_ids"])
        srank[it["id"]] = {str(l): CUR["srank"].get((l, k_)) for l in HIT_L} if k_ else None
    facts["s_rank"] = srank
    paths = dict(P34.PATHS34, **(cfg.get("paths") or {}))
    fp = Path(paths["results"]) / "lw600" / "run34" / model_key / f"{stage}{cfg.get('tag', '')}" / "facts34d.json"
    fp.parent.mkdir(parents=True, exist_ok=True)
    fp.write_text(json.dumps(facts))
    try:
        res_vol.commit()
    except Exception as e:  # noqa: BLE001
        print(f"res_vol.commit failed: {e!r}", flush=True)
    r.update(facts)
    return r


MODAL_TIMEOUT_S = 450
STARTUP_TIMEOUT_S = 90
if modal is not None:
    app = modal.App(os.environ.get("LW600_APP34D", "lw600-r34d"))
    hf_vol = modal.Volume.from_name("jspace-hf-cache", create_if_missing=True)
    res_vol = modal.Volume.from_name("paperA-results", create_if_missing=True)
    PATHS34 = P34.PATHS34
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
        .pip_install("wordfreq==3.1.1")
        .env({"HF_HOME": "/cache/hf", "TOKENIZERS_PARALLELISM": "false", "PYTHONPATH": "/root/src"})
        .add_local_dir(str(V1 / "src" / "jsp"), "/root/src/jsp")
        .add_local_file(str(V1 / "src" / "jsp" / "data" / "lens-eval-multihop.json"), PATHS34["mh"])
        .add_local_file(str(V1 / "src" / "jsp" / "data" / "probe-swap.json"), PATHS34["ps"])
        .add_local_file(str(WS / P34.OLD_REL), PATHS34["old"])
        .add_local_file(str(WS / P34.OLD_RES_REL), PATHS34["old_res"])
        .add_local_file(str(WS / P34.ITEMS22_REL), PATHS34["items22"])
        .add_local_file(str(_HERE.parent / "run34_probe.py"), f"{CODE}/run34_probe.py")
    )
    SECRETS = [modal.Secret.from_name("huggingface-secret")]

    @app.function(image=image, gpu="H100", volumes={"/cache": hf_vol, "/results": res_vol}, secrets=SECRETS,
                  timeout=MODAL_TIMEOUT_S, startup_timeout=STARTUP_TIMEOUT_S, memory=98304, cpu=8, scaledown_window=2)
    def run34d(model_key: str, stage: str, cfg_json: str = "{}") -> dict:
        """Run 34d: the intermediate's own-form edit (mean and zero target) with a rescaled wrong-item control on three bands and both streams"""
        return _run34d(model_key, stage, json.loads(cfg_json or "{}"), hf_vol, res_vol)
