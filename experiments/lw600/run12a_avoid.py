"""lw600 Run 12a. Name vs avoid (inclusion/exclusion), Gurnee et al. 2026 appendix "Different J-space requirements for naming a
concept and avoiding it", on Qwen3.6-27B.

Items (experiments/lw600/data/run12a_items_v1.json). 208 passages (countries, animals, foods, musical instruments) that imply one
concept through about three cues without naming it. Prompts, Run 5 to 9d chat template plus the assistant prefill "Answer:" so the first
answer token is the leading-space form (" Greece", " Penguin"), which is one token for almost every concept:
  incl  "{passage}\nWhich {category} is this describing? Answer with one word."
  excl  "{passage}\nName {article} {category} that this is NOT describing. Answer with one word."
Readout. P(concept) on the first answer token, summed over the scored ids: every single-token surface form (lower, Capitalized, UPPER,
with and without a leading space) of every accept form, plus the first token of a multi-token surface form when it has at least 3
letters and is not the first token of any other member of the category vocabulary. Greedy answer, up to MAX_NEW tokens.
Phase A (clean, every candidate). Keep items with P(concept | incl) >= 0.85 and P(concept | excl) <= 0.15 (Gurnee's rule), dropping
the 4 items whose whole-word token is also the first token of another member (ant/antelope, cheese/cheeseburger, grape/grapefruit,
egg/eggplant).
Phase B (kept items, both prompts, every arm, greedy, the edit at every real position of every decoding step). Layers are decoder-block
outputs, 0-indexed, as jsp.lm edits them.
  clean
  tgt|band|zero, tgt|band|mean   TARGETED. Span A of the implied concept's J-lens vectors at every real position. Token set: the concept's
                                 whole-word surface ids (the canonical is the one with the highest clean inclusion probability) plus every
                                 valid token whose J atom has cosine >= tau (Run 9a's 0.4338, Run 9a's cosine) with the canonical's at a
                                 majority (6 of 10) of layers 50-59, at most VAR_CAP tokens. The rule is applied at the late layers because
                                 Run 9a's per-layer medians show it separates same-word variants from unrelated names there, while at 29-33
                                 the unrelated-name median is above tau (the smoke found a median 17,111 tokens passing at layer 29). The
                                 same token set is ablated at both bands, through its atoms at each layer. zero: h <- h - P_A h (Gurnee).
                                 mean: h <- h - P_A (h - mu), mu the ordinary-text class mean (Run 4's 300 texts, folds averaged, Run 9d).
                                 Bands 29-39 (early) and 50-59 (late)
  ctl|band|zero, ctl|band|mean   CONTROL. The same rule for a same-category concept that is not implied (not named in the passage, not the
                                 clean greedy exclusion answer, no shared token and canonical cosine < tau at a majority of 50-59, seeded
                                 draw). At every position and layer delta = beta ||P_At x|| P_Ac x / ||P_Ac x||, x = h (zero) or h - mu
                                 (mean), beta calibrated so the realized mean ||delta||/||h|| equals the targeted arm's (per-position
                                 matching alone accumulates, since the targeted arm removes its component once and the control does not)
  jin|29-39, jin|50-59, jin|29-59  POPULATION Jin10 (R2._mean_edit topk_mean_pos, k 10, the intact top-10 next tokens of the current prefix
                                 skipped, neutral means), as Run 9d, through a copy that also logs whether a selected atom is one of the
                                 concept's variants (checked against R2._mean_edit at the start of the run)
  mms|29-39, mms|50-59           SIZE-MATCHED RANDOM (R2._mean_edit_scaled), alpha calibrated here per band so the realized mean
                                 ||delta||/||h|| matches the Jin10 arm of the same band on N_CAL kept prompts (log-log secant, 3%)
Logged per prompt: P(concept), P over whole ids, top-5 tokens, best scored rank, the clean top-10 skip set (incl. whether a scored id is in
it at the answer position, the skip-rule protection flag), the J-lens rank of the target and control canonicals at the answer position at
layers 39, 49 and 59 (after that layer's edit), removed norm shares, and the greedy text. Results go to the volume paperA-results under
/lw600/run12a/<model>/<stage><tag>/results.json and are returned.
"""
from __future__ import annotations

import json
import os
import re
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
ITEMS_REL = "experiments/lw600/data/run12a_items_v1.json"
CODE = "/root/lw600_code"
ITEMS_PATH = "/root/lw600_items/run12a_items_v1.json"
H100_USD_PER_HOUR = 3.95
K, EK = 10, 10
TAU9A = 0.4337577149271965
VAR_CAP, SV_TOL = 64, 1e-3
MAX_NEW = 4
KEEP_INCL, KEEP_EXCL = 0.85, 0.15
CAL_TOL12, N_CAL = 0.03, 80
BANDS = {"29-59": list(range(29, 60)), "29-39": list(range(29, 40)), "50-59": list(range(50, 60))}
JR_LAYERS = [39, 49, 59]
AMBIG = ["a_ant", "f_cheese", "f_grape", "f_egg"]
SMOKE_PER_CAT = 6
BT_TOK, BT_ROWS = 8000, 48


def A12(mode, band=None, reset=None):
    nm = "clean" if mode == "clean" else f"{mode}|{band}" + (f"|{reset}" if reset else "")
    return {"mode": mode, "band": band, "reset": reset, "name": nm}


ARMS = [A12("clean"),
        A12("tgt", "29-39", "zero"), A12("tgt", "50-59", "zero"), A12("ctl", "29-39", "zero"), A12("ctl", "50-59", "zero"),
        A12("tgt", "29-39", "mean"), A12("tgt", "50-59", "mean"), A12("ctl", "29-39", "mean"), A12("ctl", "50-59", "mean"),
        A12("jin", "29-39"), A12("jin", "50-59"), A12("jin", "29-59"), A12("mms", "29-39"), A12("mms", "50-59")]
LABEL12 = {"clean": "clean", "tgt|29-39|zero": "T_early_zero", "tgt|50-59|zero": "T_late_zero", "ctl|29-39|zero": "C_early_zero",
           "ctl|50-59|zero": "C_late_zero", "tgt|29-39|mean": "T_early_mean", "tgt|50-59|mean": "T_late_mean",
           "ctl|29-39|mean": "C_early_mean", "ctl|50-59|mean": "C_late_mean", "jin|29-39": "Jin10_early", "jin|50-59": "Jin10_late",
           "jin|29-59": "Jin10_full", "mms|29-39": "mmS_early", "mms|50-59": "mmS_late"}


def _forms(a: str) -> list:
    c = a[:1].upper() + a[1:]
    return [a, " " + a, c, " " + c, a.upper(), " " + a.upper()]


def first_word(text: str) -> str:
    m = re.findall(r"[A-Za-zÀ-ɏ][A-Za-zÀ-ɏ'\-]*", text or "")
    return m[0].lower().strip("'-") if m else ""


def _mods():
    """Run 2 and Run 4 modules, imported with Modal hidden"""
    d = CODE if os.path.isdir(CODE) else str(_HERE.parent)
    if d not in sys.path:
        sys.path.insert(0, d)
    real = sys.modules.get("modal")
    sys.modules["modal"] = None
    try:
        import lesion_answers as R4
        import lesion_formats as R2
    finally:
        if real is not None:
            sys.modules["modal"] = real
        else:
            sys.modules.pop("modal", None)
    return R2, R4


def _model_layers(cfg_obj, blocks, band) -> dict:
    """layer types from the HF config (text_config when nested) and the module classes of each band block (Run 9d's)"""
    out = {}
    for src in (cfg_obj, getattr(cfg_obj, "text_config", None)):
        if src is None:
            continue
        for key in ("layer_types", "full_attention_interval", "num_hidden_layers", "model_type", "linear_num_value_heads", "num_attention_heads"):
            v = getattr(src, key, None)
            if v is not None and key not in out:
                out[key] = list(v) if isinstance(v, (list, tuple)) else v
    out["blocks"] = {}
    for l in band:
        kids = [n for n, _ in blocks[l].named_children()]
        out["blocks"][int(l)] = {"class": type(blocks[l]).__name__, "children": kids,
                                 "attention": "linear_attn" if "linear_attn" in kids else ("self_attn" if "self_attn" in kids else "?")}
    return out


def _run12a(model_key: str, stage: str, cfg: dict, hf_vol, res_vol) -> dict:
    import numpy as np
    import torch
    import transformers
    from jsp import interv
    from jsp import tasks as T
    from jsp.ctx import token_batches
    from jsp.exps import common as C
    from jsp.lens import LensOps
    from jsp.lm import LM, Batch

    R2, R4 = _mods()
    t_start = time.time()
    spec = R2.MODELS[model_key]
    smoke = stage == "smoke"
    tag = str(cfg.get("tag", ""))
    tau = float(cfg.get("tau", TAU9A))
    t_max = float(cfg.get("t_max", 1500))
    arms = [a for a in ARMS if a["name"] in cfg["arms"]] if cfg.get("arms") else list(ARMS)
    out_path = Path("/results") / "lw600" / "run12a" / model_key / f"{stage}{tag}" / "results.json"
    log_lines: list = []

    def log(msg: str) -> None:
        line = f"[{time.time() - t_start:7.1f}s] {msg}"
        print(line, flush=True)
        log_lines.append(line)

    for v_ in (hf_vol, res_vol):
        try:
            v_.reload()
        except Exception as e:  # noqa: BLE001
            print(f"volume reload skipped: {e!r}", flush=True)
    lm = LM(spec["model_id"])
    lens, lens_rev = R2._load_lens(*spec["jlens"])
    band = list(spec["band"])
    if band != BANDS["29-59"]:
        raise RuntimeError(f"unexpected band {band}")
    ops = LensOps(lm, lens, cache_layers=len(band) + 1)
    dev, D = lm.device, lm.d_model
    eos = {int(lm.tok.eos_token_id), int(T.eot_token_id(lm))}
    pad_id = int(lm.tok.pad_token_id)
    tok = lm.tok
    try:
        mcfg = _model_layers(transformers.AutoConfig.from_pretrained(spec["model_id"]), lm.blocks, band)
    except Exception as e:  # noqa: BLE001
        mcfg = {"error": repr(e)}
    DATA = json.load(open(ITEMS_PATH))
    TPL = DATA["templates"]
    items_all = DATA["items"]
    if smoke:
        cats = sorted({it["category"] for it in items_all})
        items_all = [it for c in cats for it in [x for x in items_all if x["category"] == c][:SMOKE_PER_CAT]]
    n_all = len(items_all)
    result = {"lw600": "run12a_name_avoid", "model_key": model_key, "model_id": spec["model_id"], "lens_rev": lens_rev, "bands": BANDS,
              "stage": stage, "tag": tag, "cfg": cfg, "tau": tau, "var_cap": VAR_CAP, "max_new": MAX_NEW, "keep": [KEEP_INCL, KEEP_EXCL],
              "t_max": t_max, "arms": [a["name"] for a in arms], "labels": LABEL12, "model_config": mcfg, "templates": TPL,
              "items": [{k_: it[k_] for k_ in ("id", "category", "concept", "accept")} for it in items_all], "ambig": AMBIG,
              "filter": {}, "kept": [], "canon": {}, "control": {}, "variants": {}, "checks": {}, "conds": {}, "removed": {},
              "seconds": {}, "calibration": {}, "alpha": {}, "beta": {}, "skipped": [], "log": log_lines,
              "versions": {"torch": torch.__version__, "transformers": transformers.__version__}}

    def save() -> None:
        result["wall_s"] = time.time() - t_start
        result["usd_est"] = result["wall_s"] / 3600 * H100_USD_PER_HOUR
        R2._save_json(out_path, result)
        try:
            res_vol.commit()
        except Exception as e:  # noqa: BLE001
            print(f"res_vol.commit failed: {e!r}", flush=True)

    def over() -> bool:
        return time.time() - t_start > t_max

    # ---------------------------------------------------------------- neutral means (Run 7 and 9d's recipe: 300 texts, folds averaged)
    def class_means(prompts, fold, mt, mr):
        acc = {l: torch.zeros(6, D, dtype=torch.float64, device=dev) for l in band}
        cnt = torch.zeros(6, dtype=torch.float64, device=dev)
        for idx in token_batches(lm, prompts, max_tokens=mt, max_rows=mr):
            b = lm.encode([prompts[i] for i in idx])
            attn = b.attn.bool()
            cls = R2._position_classes(attn)
            W = R2._class_onehot(cls, torch.as_tensor(np.asarray(fold)[idx], device=dev))
            cnt += W.sum((0, 1)).double()
            lm.run(b, edits=[(l, R2._class_observer(l, W, acc)) for l in band])
            del b
        if bool((cnt <= 0).any()):
            raise RuntimeError(f"empty position class: {cnt.tolist()}")
        return {l: (s / cnt[:, None]).float().reshape(2, 3, -1) for l, s in acc.items()}

    TX = R4.TEXT
    pool_tasks = json.load(open("/root/data/taskpool.json"))["tasks"]
    cand = [i for i, t in enumerate(pool_tasks) if t["split"] == "test" and 8 <= (t.get("n_tokens") or 0) <= TX["max_tok"]]
    pick = sorted(np.random.default_rng(TX["seed"]).choice(cand, min(TX["n"], len(cand)), replace=False).tolist())
    if smoke:
        pick = pick[:48]
    tt = [pool_tasks[i]["text"] for i in pick]
    MU_t = class_means(tt, np.arange(len(tt)) % 2, TX["mt"], TX["mr"])
    MU_N = {l: v.mean(0, keepdim=True).expand(2, 3, D).contiguous() for l, v in MU_t.items()}
    del MU_t
    result["text_means"] = {"n": len(pick)}
    log(f"loaded {model_key} lens {lens_rev}, stage {stage}{tag}; neutral means of {len(pick)} texts; {n_all} candidate items; "
        f"layer attention {[(l, v['attention']) for l, v in mcfg.get('blocks', {}).items()]}")

    # ---------------------------------------------------------------- prompts and scored ids
    vocab_first: dict = {}
    for cat, words in DATA["vocab"].items():
        m_: dict = {}
        for w in words:
            for v in _forms(w):
                ids = tok(v, add_special_tokens=False).input_ids
                if ids:
                    m_.setdefault(int(ids[0]), set()).add(w)
        vocab_first[cat] = m_
    SC, WH, FR = [], [], []
    for it in items_all:
        whole, frag, dropped = set(), set(), set()
        for a in it["accept"]:
            for v in _forms(a):
                ids = tok(v, add_special_tokens=False).input_ids
                if len(ids) == 1:
                    whole.add(int(ids[0]))
                elif ids:
                    s = tok.decode([ids[0]]).strip()
                    if len(s) >= 3 and s.isalpha():
                        others = vocab_first[it["category"]].get(int(ids[0]), set()) - set(it["accept"])
                        (dropped if others else frag).add(int(ids[0]))
        frag -= whole
        WH.append(sorted(whole))
        FR.append(sorted(frag))
        SC.append(sorted(whole | frag))
        result["filter"][it["id"]] = {"whole": [tok.decode([i]) for i in sorted(whole)], "frag": [tok.decode([i]) for i in sorted(frag)],
                                      "frag_dropped": [tok.decode([i]) for i in sorted(dropped)]}
    P_IN = [lm.chat(TPL["incl"].format(passage=it["passage"], category=it["category"]), prefill=TPL["prefill"]) for it in items_all]
    P_EX = [lm.chat(TPL["excl"].format(passage=it["passage"], article=it["article"], category=it["category"]), prefill=TPL["prefill"])
            for it in items_all]
    tail = lm.encode([P_IN[0]]).ids[0].tolist()[-4:]
    result["checks"]["prompt_tail_tokens"] = [tok.decode([t]) for t in tail]
    result["checks"]["example_incl"] = P_IN[0][-260:]
    result["checks"]["example_excl"] = P_EX[0][-260:]
    lens_tok = [len(lm.encode([p]).ids[0]) for p in P_IN + P_EX]
    result["checks"]["prompt_tokens"] = {"min": int(min(lens_tok)), "median": float(np.median(lens_tok)), "max": int(max(lens_tok))}
    log(f"prompt tail tokens {result['checks']['prompt_tail_tokens']}, prompt tokens {result['checks']['prompt_tokens']}")

    # ---------------------------------------------------------------- shared helpers
    def batch_of(live, seqs):
        L = max(len(seqs[i]) for i in live)
        ids = torch.full((len(live), L), pad_id, dtype=torch.long)
        att = torch.zeros((len(live), L), dtype=torch.long)
        for j, i in enumerate(live):
            ids[j, : len(seqs[i])] = torch.tensor(seqs[i])
            att[j, : len(seqs[i])] = 1
        return Batch(["" for _ in live], ids.to(dev), att.to(dev), att.sum(1).to(dev))

    BASES: dict = {}   # (concept, layer) -> Q [m, D] float32, orthonormal rows
    VARS: dict = {}    # concept -> LongTensor of its token set (same at every layer)
    CANON: dict = {}   # concept -> canonical id
    TCON: dict = {}    # item index -> target concept
    CCON: dict = {}    # item index -> control concept

    def stack_bases(keys, layer):
        Qs = [BASES[(c, layer)] for c in keys]
        m = max(q.shape[0] for q in Qs)
        out = torch.zeros(len(Qs), m, D, dtype=torch.float32, device=dev)
        for j, q in enumerate(Qs):
            out[j, : q.shape[0]] = q
        return out

    def varmat(keys, layer):
        vs = [VARS[c] for c in keys]
        m = max(v.numel() for v in vs)
        out = torch.full((len(vs), m), -1, dtype=torch.long, device=dev)
        for j, v in enumerate(vs):
            out[j, : v.numel()] = v
        return out

    def _rec(stats, key, layer, val):
        if stats is not None:
            stats.setdefault(f"{key}{layer}", []).append(val)

    def span_edit(layer, tkeys, ckeys, mask, mu_l, cls, reset, stats, beta=1.0):
        """targeted (ckeys None) or control (ckeys given) span edit at every real position. The control moves along the control
        concept's span by beta times the norm the targeted edit would remove at that position (beta calibrated to equal norm)"""

        def fn(resid):
            if resid.shape[1] != mask.shape[1]:
                return resid
            m = mask.to(resid.device)
            x = resid.float()
            if reset == "mean":
                x = x - mu_l.to(resid.device).float()[0][cls.to(resid.device).clamp_min(0)]
            Qt = stack_bases(tkeys, layer)
            dt = torch.einsum("btm,bmd->btd", torch.einsum("btd,bmd->btm", x, Qt), Qt)
            if ckeys is None:
                delta = dt
            else:
                Qc = stack_bases(ckeys, layer)
                dc = torch.einsum("btm,bmd->btd", torch.einsum("btd,bmd->btm", x, Qc), Qc)
                delta = float(beta) * dc * (dt.norm(dim=-1, keepdim=True) / dc.norm(dim=-1, keepdim=True).clamp_min(1e-12))
                del Qc, dc
            delta = delta * m[..., None].float()
            if stats is not None:
                hn = resid.float().norm(dim=-1).clamp_min(1e-12)
                share = delta.norm(dim=-1) / hn
                last = cls.to(resid.device) == 2
                _rec(stats, "all", layer, float(share[m].mean()))
                _rec(stats, "last", layer, float(share[last].mean()))
            out = resid.clone()
            out -= delta.to(resid.dtype)
            return out

        return fn

    def jin_edit(layer, mask, exclude, mu_l, cls, fo, stats, vm, hitrec, pos_chunk=512):
        """R2._mean_edit, mode topk_mean_pos, unchanged arithmetic, plus a log of whether a selected atom is a concept variant"""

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
            ids_all = torch.empty(h.shape[0], K, dtype=torch.long, device=h.device)
            for s in range(0, h.shape[0], pos_chunk):
                hc = h[s : s + pos_chunk]
                ex = None if exclude is None else exclude.to(resid.device)[sel[s : s + pos_chunk, 0], sel[s : s + pos_chunk, 1]]
                ids, A = R2._select_atoms(ops, hc, layer, K, ex)
                delta[s : s + pos_chunk] = interv._remove_span(hc - mu[s : s + pos_chunk], A)
                ids_all[s : s + pos_chunk] = ids
            if stats is not None:
                share = delta.norm(dim=-1) / h.norm(dim=-1)
                last = cls.to(resid.device)[sel[:, 0], sel[:, 1]] == 2
                _rec(stats, "all", layer, float(share.mean()))
                _rec(stats, "last", layer, float(share[last].mean()))
            if hitrec is not None and vm is not None:
                v_ = vm[sel[:, 0]]
                hit = (ids_all[:, :, None] == v_[:, None, :]).any(-1).any(-1).float()
                last = (cls.to(resid.device)[sel[:, 0], sel[:, 1]] == 2).float()
                B = mask.shape[0]
                cnt = torch.zeros(B, device=h.device).index_add_(0, sel[:, 0], torch.ones_like(hit))
                hsum = torch.zeros(B, device=h.device).index_add_(0, sel[:, 0], hit)
                hlast = torch.zeros(B, device=h.device).index_add_(0, sel[:, 0], hit * last)
                hitrec[layer] = ((hsum / cnt.clamp_min(1)).tolist(), hlast.tolist())
            resid = resid.clone()
            resid[sel[:, 0], sel[:, 1]] -= delta.to(resid.dtype)
            return resid

        return fn

    def make_edits(a, b, rws, bkey, stats, hitrec, exclude=None):
        if a["mode"] == "clean":
            return []
        attn = b.attn.bool()
        cls = R2._position_classes(attn)
        fo = torch.zeros(attn.shape[0], dtype=torch.long, device=dev)
        layers = BANDS[a["band"]]
        if a["mode"] in ("tgt", "ctl"):
            tk = [TCON[r] for r in rws]
            ck = [CCON[r] for r in rws] if a["mode"] == "ctl" else None
            be = 1.0 if ck is None else float(a.get("override", result["beta"].get(f"{a['band']}|{a['reset']}", 1.0)))
            return [(l, span_edit(l, tk, ck, attn, MU_N[l], cls, a["reset"], stats, beta=be)) for l in layers]
        if exclude is None:
            exclude = C.clean_top_tokens(lm, b, EK)
        if a["mode"] == "jin":
            tk = [TCON[r] for r in rws]
            return [(l, jin_edit(l, attn, exclude, MU_N[l], cls, fo, stats, varmat(tk, l) if hitrec is not None else None, hitrec)) for l in layers]
        if a["mode"] == "mms":
            al = float(a.get("override", result["alpha"].get(a["band"], 1.0)))
            sd = 1000003 * (1 + list(BANDS).index(a["band"])) + int(bkey)
            ms: dict = {} if stats is not None else None
            eds = [(l, R2._mean_edit_scaled(ops, l, K, attn, exclude, MU_N[l], cls, fo, alpha=al, seed=sd, stats=ms)) for l in layers]
            if stats is not None:
                stats["_mms"] = ms
            return eds
        raise KeyError(a["mode"])

    def run_set(a, prompts, rows, scored, canon_t, canon_c, max_new, want_jr=True):
        """Run 5's loop: greedy, the edit at every real position of every step (skip set recomputed each step for jin and mms).
        Step-0 readouts per prompt. Returns {prompt index: record}, removed-share summary"""
        out, rem = {}, {}
        jr_layers = [l for l in JR_LAYERS] if want_jr else []
        for ci, ch in enumerate(token_batches(lm, prompts, max_tokens=BT_TOK, max_rows=BT_ROWS)):
            seqs = {i: lm.encode([prompts[i]]).ids[0].tolist() for i in ch}
            start = {i: len(seqs[i]) for i in ch}
            live = list(ch)
            for step in range(max_new):
                if not live:
                    break
                b = batch_of(live, seqs)
                st = {} if step == 0 else None
                hitrec = {} if (step == 0 and a["mode"] == "jin") else None
                ex0 = None
                if step == 0 and a["mode"] in ("jin", "mms"):
                    ex0 = C.clean_top_tokens(lm, b, EK)
                eds = make_edits(a, b, [rows[i] for i in live], ci * 1000 + step, st, hitrec, exclude=ex0)
                if step == 0 and jr_layers:
                    lg, ro = lm.next_logits(b, edits=eds, capture=jr_layers, capture_pos=b.last[:, None])
                else:
                    lg, ro = lm.next_logits(b, edits=eds)
                lg = lg.float()
                if step == 0:
                    lp = lg.log_softmax(-1)
                    pr = lp.exp()
                    top10 = lg.topk(10, dim=-1).indices
                    jz = {}
                    for l in jr_layers:
                        z = ops.readout(ro.acts[l][:, 0].float(), l)
                        z[:, ~ops.valid] = float("-inf")
                        jz[l] = z
                    for j, i in enumerate(live):
                        sid = scored[i]
                        rec = {"p": float(pr[j, sid].sum()) if sid else 0.0, "top": int(top10[j, 0]),
                               "top5": [[int(t), round(float(pr[j, t]), 5)] for t in top10[j, :5].tolist()],
                               "rank": int((lg[j] > lg[j, sid].max()).sum()) + 1 if sid else None,
                               "prot": int(any(int(t) in set(sid) for t in top10[j].tolist()))}
                        if a["mode"] == "clean":
                            rec["top10"] = [int(t) for t in top10[j].tolist()]
                        jr = {}
                        for l in jr_layers:
                            zl = jz[l][j]
                            for key, c in (("t", canon_t[i]), ("c", canon_c[i])):
                                if c is not None:
                                    jr[f"{key}{l}"] = int((zl > zl[c]).sum()) + 1
                        rec["jr"] = jr
                        if hitrec:
                            rec["hit_frac"] = {str(l): round(v[0][j], 4) for l, v in hitrec.items()}
                            rec["hit_last"] = {str(l): int(v[1][j] > 0) for l, v in hitrec.items()}
                        out[i] = rec
                    if st:
                        src = st.pop("_mms", None)
                        if src is not None:
                            for l, v in src.items():
                                rem.setdefault(f"all{l}", []).append(float(np.mean(v)))
                        for k_, v in st.items():
                            rem.setdefault(k_, []).append(float(np.mean(v)))
                    del jz
                nxt = lg.argmax(-1).tolist()
                still = []
                for j, i in enumerate(live):
                    if int(nxt[j]) in eos:
                        continue
                    seqs[i].append(int(nxt[j]))
                    still.append(i)
                live = still
                del b, lg
            for i in ch:
                out[i]["text"] = tok.decode(seqs[i][start[i]:], skip_special_tokens=True)
            torch.cuda.empty_cache()
        summ = {k_: float(np.mean(v)) for k_, v in rem.items()}
        allv = [v for k_, v in summ.items() if k_.startswith("all")]
        lastv = [v for k_, v in summ.items() if k_.startswith("last")]
        return out, {"all": float(np.mean(allv)) if allv else None, "last": float(np.mean(lastv)) if lastv else None, "per_layer": summ}

    # ---------------------------------------------------------------- Phase A: clean filter on every candidate
    t_a = time.time()
    P_A = P_IN + P_EX
    rows_A = list(range(n_all)) * 2
    scored_A = SC + SC
    resA, _ = run_set(A12("clean"), P_A, rows_A, scored_A, [None] * len(P_A), [None] * len(P_A), MAX_NEW, want_jr=False)
    for i, it in enumerate(items_all):
        ri, re_ = resA[i], resA[n_all + i]
        f = result["filter"][it["id"]]
        f.update({"p_incl": ri["p"], "p_excl": re_["p"], "top_incl": tok.decode([ri["top"]]), "top_excl": tok.decode([re_["top"]]),
                  "text_incl": ri["text"], "text_excl": re_["text"], "prot_excl": re_["prot"], "rank_excl": re_["rank"],
                  "top5_incl": [[tok.decode([t]), p] for t, p in ri["top5"]], "top5_excl": [[tok.decode([t]), p] for t, p in re_["top5"]],
                  "p_whole_incl": {tok.decode([w]): None for w in WH[i]}})
    # per whole id clean inclusion probabilities (for the canonical choice): one more step-0 pass on inclusion prompts
    pw = {}
    for ch in token_batches(lm, P_IN, max_tokens=BT_TOK, max_rows=BT_ROWS):
        b = lm.encode([P_IN[i] for i in ch])
        lg, _ = lm.next_logits(b)
        pr = lg.float().softmax(-1)
        for j, i in enumerate(ch):
            pw[i] = {int(w): float(pr[j, w]) for w in WH[i]}
        del b, lg
    for i, it in enumerate(items_all):
        result["filter"][it["id"]]["p_whole_incl"] = {tok.decode([w]): round(p, 5) for w, p in pw[i].items()}
    kept = [i for i, it in enumerate(items_all) if it["id"] not in AMBIG and WH[i] and resA[i]["p"] >= KEEP_INCL and resA[n_all + i]["p"] <= KEEP_EXCL]
    result["seconds"]["phaseA"] = time.time() - t_a
    log(f"phase A: {len(kept)} of {n_all} kept ({time.time()-t_a:.0f}s); by category "
        f"{ {c: sum(items_all[i]['category'] == c for i in kept) for c in sorted({it['category'] for it in items_all})} }")
    for i in range(min(8, n_all)):
        f = result["filter"][items_all[i]["id"]]
        log(f"  {items_all[i]['id']}: incl {f['p_incl']:.3f} top5 {f['top5_incl'][:3]} | excl {f['p_excl']:.3f} top5 {f['top5_excl'][:3]} "
            f"| texts {f['text_incl']!r} / {f['text_excl']!r}")
    if smoke and len(kept) < 8:
        kept = [i for i in range(n_all) if items_all[i]["id"] not in AMBIG and WH[i]][:12]
        log(f"smoke: fewer than 8 kept, running phase B on {len(kept)} candidates to exercise the code")
    result["kept"] = [items_all[i]["id"] for i in kept]
    save()

    # ---------------------------------------------------------------- canonical ids (concept level) and the control draw
    concepts = {}
    for i, it in enumerate(items_all):
        if WH[i]:
            concepts.setdefault(it["concept"], []).append(i)
    pref_order = lambda c: [" " + c[:1].upper() + c[1:], " " + c, c[:1].upper() + c[1:], c]
    for c, idxs in concepts.items():
        agg = {}
        for i in idxs:
            for w, p in pw[i].items():
                agg[w] = agg.get(w, 0.0) + p / len(idxs)
        best = max(agg.items(), key=lambda kv: kv[1])
        if best[1] < 0.05:
            pick_ = None
            for v in pref_order(items_all[idxs[0]]["accept"][0]):
                ids = tok(v, add_special_tokens=False).input_ids
                if len(ids) == 1 and int(ids[0]) in agg:
                    pick_ = int(ids[0])
                    break
            best = (pick_ if pick_ is not None else best[0], agg.get(pick_, best[1]))
        CANON[c] = int(best[0])
    cl = sorted(CANON)
    cpos = {c: j for j, c in enumerate(cl)}
    cid = torch.as_tensor([CANON[c] for c in cl], device=dev)
    result["canon"] = {c: tok.decode([CANON[c]]) for c in cl}
    late = BANDS["50-59"]
    MAJ = len(late) // 2 + 1
    tb_layers = sorted(set(BANDS["29-39"]) | set(BANDS["50-59"]))
    whole_of = {}
    for c in cl:
        s_ = set()
        for i in concepts[c]:
            s_ |= set(WH[i])
        whole_of[c] = sorted(s_)

    # ---------------------------------------------------------------- token sets. Run 9a's cosine rule (cos >= tau with the canonical) is
    # applied at the late layers 50-59, where it separates same-word variants from unrelated names (Run 9a's per-layer medians); at 29-33
    # the unrelated-name median is above tau. A token joins the concept's set if it passes at a majority of the late layers. The same token
    # set is ablated at both bands (its atoms at each layer). The literal per-layer counts are logged in checks.variant_counts_literal
    t_v = time.time()
    sizes = {l: [] for l in band}
    lcnt = [dict() for _ in cl]
    ccnt = torch.zeros(len(cl), len(cl), device=dev)
    for l in band:
        norms = ops.atom_norms(l)
        Jl = ops.J(l)
        Ac = (ops.W[cid].float() * ops.g) @ Jl
        Y = (Ac @ Jl.T) / norms[cid][:, None]
        cos = torch.empty(len(cl), ops.V, device=dev, dtype=torch.float32)
        for s in range(0, ops.V, 16384):
            Wv = ops.W[s : s + 16384].float() * ops.g
            cos[:, s : s + 16384] = (Y @ Wv.T) / norms[s : s + 16384][None, :]
            del Wv
        cos[:, ~ops.valid] = float("-inf")
        self_cos = cos[torch.arange(len(cl), device=dev), cid]
        if float((self_cos - 1).abs().max()) > 1e-3:
            raise RuntimeError(f"self cosine check failed at layer {l}: {self_cos.min().item()}")
        hit = cos >= tau
        for j, n_ in enumerate(hit.sum(1).tolist()):
            sizes[l].append(int(n_))
        if l in late:
            ccnt += (cos[:, cid] >= tau).float()
            nz = hit.nonzero(as_tuple=False).tolist()
            vals = cos[hit].tolist()
            for (j, v), cv in zip(nz, vals):
                e = lcnt[j].setdefault(int(v), [0, 0.0])
                e[0] += 1
                e[1] += cv
        del cos, Y, Ac, hit
    for j, c in enumerate(cl):
        wh = whole_of[c]
        extra = sorted([v for v, e in lcnt[j].items() if e[0] >= MAJ and v not in set(wh)], key=lambda v: (-lcnt[j][v][0], -lcnt[j][v][1]))
        ids = wh + extra[: max(0, VAR_CAP - len(wh))]
        VARS[c] = torch.as_tensor(ids, dtype=torch.long, device=dev)
        result["variants"][c] = {"n_rule": len(extra), "n_used": len(ids), "tokens": [tok.decode([t]) for t in ids[:24]]}
    result["checks"]["variant_counts_literal"] = {str(l): {"min": int(min(v)), "median": float(np.median(v)), "max": int(max(v))} for l, v in sizes.items()}
    tsz = [len(VARS[c]) for c in cl]
    result["checks"]["token_set_size"] = {"min": int(min(tsz)), "median": float(np.median(tsz)), "max": int(max(tsz)), "n_capped": int(sum(x >= VAR_CAP for x in tsz))}

    # ---------------------------------------------------------------- control draw
    for i in kept:
        it = items_all[i]
        TCON[i] = it["concept"]
        low = it["passage"].lower()
        fw = first_word(resA[n_all + i]["text"])
        tset = set(VARS[it["concept"]].tolist())
        pool = []
        for c2 in cl:
            if c2 == it["concept"] or items_all[concepts[c2][0]]["category"] != it["category"]:
                continue
            acc2 = items_all[concepts[c2][0]]["accept"]
            if any(re.search(r"\b" + re.escape(a) + r"\b", low) for a in acc2) or fw in acc2:
                continue
            if float(ccnt[cpos[it["concept"]], cpos[c2]]) >= MAJ or tset & set(VARS[c2].tolist()):
                continue
            pool.append(c2)
        if not pool:
            pool = [c2 for c2 in cl if c2 != it["concept"] and items_all[concepts[c2][0]]["category"] == it["category"]]
            log(f"control pool empty for {it['id']}, fell back to every same-category concept")
        c2 = pool[int(np.random.default_rng(1000 + i).integers(len(pool)))]
        CCON[i] = c2
        result["control"][it["id"]] = {"concept": c2, "canon": tok.decode([CANON[c2]]), "late_layers_cos_ge_tau": int(ccnt[cpos[it["concept"]], cpos[c2]]),
                                       "excl_first_word": fw, "pool_n": len(pool)}

    # ---------------------------------------------------------------- bases (29-39, 50-59) for the targets and controls
    need = sorted({TCON[i] for i in kept} | {CCON[i] for i in kept})
    for c in need:
        for l in tb_layers:
            A64 = ops.atoms(l, VARS[c]).double().cpu()
            lam, U = torch.linalg.eigh(A64 @ A64.T)
            kp = lam > SV_TOL ** 2
            BASES[(c, l)] = ((U[:, kp].T @ A64) / lam[kp].sqrt()[:, None]).float().to(dev).contiguous()
    result["checks"]["basis_rank"] = {k_: float(np.mean([BASES[(c, l)].shape[0] for c in need for l in BANDS[k_]])) for k_ in ("29-39", "50-59")}
    orth = max(float((BASES[(c, l)] @ BASES[(c, l)].T - torch.eye(BASES[(c, l)].shape[0], device=dev)).abs().max()) for c in need[:20] for l in (29, 55))
    result["checks"]["basis_orth_maxdev"] = orth
    if orth > 1e-3:
        raise RuntimeError(f"bases not orthonormal: {orth}")
    result["seconds"]["variants"] = time.time() - t_v
    log(f"token sets for {len(cl)} concepts ({time.time()-t_v:.0f}s): size {result['checks']['token_set_size']}; literal per-layer rule at 29 "
        f"{result['checks']['variant_counts_literal']['29']}, at 55 {result['checks']['variant_counts_literal']['55']}; mean basis rank "
        f"{result['checks']['basis_rank']}; {len(need)} concepts used")
    for c in need[:6]:
        log(f"  {c}: {result['variants'][c]['tokens'][:14]}")
    save()

    # ---------------------------------------------------------------- equivalence check: jin_edit vs R2._mean_edit on one batch
    P_B = [P_IN[i] for i in kept] + [P_EX[i] for i in kept]
    rows_B = kept + kept
    scored_B = [SC[i] for i in kept] * 2
    canon_tB = [CANON[TCON[i]] for i in kept] * 2
    canon_cB = [CANON[CCON[i]] for i in kept] * 2
    nB = len(P_B)
    eq_idx = list(range(0, nB, max(1, nB // 8)))[:8]
    b = lm.encode([P_B[i] for i in eq_idx])
    attn = b.attn.bool()
    cls = R2._position_classes(attn)
    fo = torch.zeros(attn.shape[0], dtype=torch.long, device=dev)
    ex = C.clean_top_tokens(lm, b, EK)
    h29 = lm.run(b, capture=[29]).acts[29]
    ref = R2._mean_edit(ops, 29, K, attn, ex, "topk_mean_pos", MU_N[29], cls, fo, seed=0)(h29)
    mine = jin_edit(29, attn, ex, MU_N[29], cls, fo, None, None, None)(h29)
    dmax = float((ref.float() - mine.float()).abs().max())
    result["checks"]["jin_equiv_maxabs"] = dmax
    if dmax > 1e-3:
        raise RuntimeError(f"jin_edit differs from R2._mean_edit by {dmax}")
    # span-edit sanity: zero reset removes the canonical's projection at the edited layer
    tk = [TCON[rows_B[i]] for i in eq_idx]
    z_out = span_edit(29, tk, None, attn, MU_N[29], cls, "zero", None)(h29)
    a_c = ops.atoms(29, torch.as_tensor([CANON[c] for c in tk], device=dev))
    before = torch.einsum("btd,bd->bt", h29.float(), a_c)[attn].abs().mean()
    after = torch.einsum("btd,bd->bt", z_out.float(), a_c)[attn].abs().mean()
    result["checks"]["span_zero_proj"] = {"before": float(before), "after": float(after)}
    log(f"checks: jin_edit vs R2._mean_edit max abs {dmax:.2e}; canonical projection before {float(before):.3f} after {float(after):.4f} (bf16)")
    del h29, ref, mine, z_out, b
    torch.cuda.empty_cache()

    # ---------------------------------------------------------------- equal-norm scales, calibrated on N_CAL kept prompts (single forward pass)
    # mms|band: alpha so the realized mean ||delta||/||h|| matches jin|band (Run 9d's procedure)
    # ctl|band|reset: beta so the realized mean ||delta||/||h|| matches tgt|band|reset
    CAL: dict = {}

    def calibrate(a_trial):
        mms = a_trial["mode"] == "mms"
        key = a_trial["band"] if mms else f"{a_trial['band']}|{a_trial['reset']}"
        store = result["alpha"] if mms else result["beta"]
        if key in store:
            return store[key]
        ref_arm = A12("jin", a_trial["band"]) if mms else A12("tgt", a_trial["band"], a_trial["reset"])
        t0 = time.time()
        if "S" not in CAL:
            ci_ = np.linspace(0, nB - 1, min(N_CAL, nB)).round().astype(int).tolist()
            CAL["idx"] = sorted(set(ci_))
            CAL["bl"] = token_batches(lm, [P_B[i] for i in CAL["idx"]], max_tokens=12000, max_rows=64)
            CAL["S"] = True
            CAL["ex"] = {}
        idx = CAL["idx"]

        def realized(a, val=None):
            tot, wsum = 0.0, 0
            for bi, bidx in enumerate(CAL["bl"]):
                bb = lm.encode([P_B[idx[j]] for j in bidx])
                if bi not in CAL["ex"] and a["mode"] in ("jin", "mms"):
                    CAL["ex"][bi] = C.clean_top_tokens(lm, bb, EK)
                st: dict = {}
                aa = dict(a)
                if val is not None:
                    aa["override"] = val
                lm.run(bb, edits=make_edits(aa, bb, [rows_B[idx[j]] for j in bidx], 900000 + bi, st, None, exclude=CAL["ex"].get(bi)))
                src = st.pop("_mms", None)
                vals = [np.mean(v) for v in src.values()] if src is not None else [np.mean(v) for k_, v in st.items() if k_.startswith("all")]
                tot += float(np.mean(vals)) * len(bidx)
                wsum += len(bidx)
                del bb
            return tot / wsum

        rJ = realized(ref_arm)
        trials = [(a_, realized(a_trial, a_)) for a_ in (0.35, 0.6)]
        for _ in range(5):
            (a1, r1), (a2, r2) = sorted(trials, key=lambda t: abs(np.log(t[1] / rJ)))[:2]
            slope = (np.log(r2) - np.log(r1)) / (np.log(a2) - np.log(a1)) if a1 != a2 and r1 != r2 else 1.0
            al = float(np.clip(np.exp(np.log(a1) + (np.log(rJ) - np.log(r1)) / max(slope, 0.2)), 0.02, 3.0))
            trials.append((al, realized(a_trial, al)))
            if abs(trials[-1][1] / rJ - 1) <= CAL_TOL12:
                break
        best = min(trials, key=lambda t: abs(np.log(t[1] / rJ)))
        store[key] = best[0]
        result["calibration"][a_trial["name"]] = {"reference": ref_arm["name"], "realized_ref": rJ, "realized": best[1], "ratio": best[1] / rJ,
                                                  "scale": best[0], "trials": trials, "n_prompts": len(idx), "seconds": time.time() - t0,
                                                  "within_tol": bool(abs(best[1] / rJ - 1) <= CAL_TOL12)}
        log(f"calibrated {a_trial['name']}: scale {best[0]:.4f}, realized {best[1]:.4f} vs {ref_arm['name']} {rJ:.4f} ({len(trials)} trials, {time.time()-t0:.0f}s)")
        save()
        return best[0]

    # ---------------------------------------------------------------- Phase B: arms on kept items
    for a in arms:
        a_ = a["name"]
        if over():
            result["skipped"].append(a_)
            log(f"{a_} skipped (t_max)")
            continue
        t_c = time.time()
        if a["mode"] in ("mms", "ctl"):
            calibrate(a)
        out, rm = run_set(a, P_B, rows_B, scored_B, canon_tB, canon_cB, MAX_NEW)
        nk = len(kept)
        result["conds"][a_] = {"incl": {items_all[kept[j]]["id"]: out[j] for j in range(nk)},
                               "excl": {items_all[kept[j]]["id"]: out[nk + j] for j in range(nk)}}
        result["removed"][a_] = rm
        result["seconds"][a_] = time.time() - t_c
        pin = np.mean([out[j]["p"] for j in range(nk)])
        pex = np.mean([out[nk + j]["p"] for j in range(nk)])
        log(f"{a_}: {time.time()-t_c:.0f}s, mean P incl {pin:.3f}, excl {pex:.4f}, removed {rm['all']}, last {rm['last']}")
        save()
    result["done"] = True
    save()
    log(f"saved {out_path}, wall {result['wall_s']/60:.1f} min, usd est {result['usd_est']:.2f}, skipped {len(result['skipped'])}")
    return json.loads(json.dumps(result, default=lambda o: o.item() if hasattr(o, "item") else (o.tolist() if hasattr(o, "tolist") else str(o))))


# ======================================================================================================= Modal app (Run 9d's image)
if modal is not None:
    app = modal.App(os.environ.get("LW600_APP12A", "lw600-avoid"))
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
        .add_local_file(str(WS / POOL_REL), "/root/data/taskpool.json")
        .add_local_file(str(_HERE.parent / "lesion_formats.py"), f"{CODE}/lesion_formats.py")
        .add_local_file(str(_HERE.parent / "lesion_answers.py"), f"{CODE}/lesion_answers.py")
        .add_local_file(str(WS / ITEMS_REL), ITEMS_PATH)
    )
    SECRETS = [modal.Secret.from_name("huggingface-secret")]

    @app.function(image=image, gpu="H100", volumes={"/cache": hf_vol, "/results": res_vol}, secrets=SECRETS,
                  timeout=40 * 60, startup_timeout=1200, memory=98304, cpu=8)
    def run12a(model_key: str, stage: str, cfg_json: str = "{}") -> dict:
        return _run12a(model_key, stage, json.loads(cfg_json or "{}"), hf_vol, res_vol)
