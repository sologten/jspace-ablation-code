"""lw600 Run 34: the paper's top-10 J-lens ablation (Gurnee et al. 3.5.2) with answer-sparing and intermediate-sparing arms, on four bands, plus a
matched one-step stream. Qwen3.6-27B, Gurnee et al.'s J-lens (neuronpedia qwen-n1000). One container: app lw600-r34, function run34.
Pre-registration: LW600_prereg_run34.md and LW600_prereg_run34_addendum.md (binding).

Held to paper_A/jabl/run_fig22_replication.py (the "old script"; copied into the image and imported, never modified): its MODELS["qwen27"]
(model, lens file and revisions), its _load_lens, its item loader _load_anthropic_items (149 unique prompts of lens-eval-multihop.json and
probe-swap.json), its _cloze_fixed and clean-correct filter (same batching), K = 10, EK = 10 (the clean top-10 next tokens are never selected),
its position classes, cross-fitted class means (two folds by item index) and _orth_against. The edit make_edit34 is the old _make_edit's
arithmetic for raw_zero, raw_mean and rand_raw line for line (run34_cputest.py checks the logits are bitwise equal on a tiny model), with three
additions: (a) sparing: after the 10 vectors are selected at a position, A <- _orth_against(A, E) with E the unit J vectors of the item's
sparing set at that layer (rows whose set is empty keep A untouched, so an empty set is exactly L0); (b) rand_mean (logged extra, not
pre-registered): a random direction of raw_mean's removed norm; (c) logging. rand_raw replays the old seeds on the HEAVY band
(S2._jab_seed(0, 10 * stream + 2, batch, 5), stream 1, the old heavy index 2), so HEAVY L0 zero / mean and rand_raw must equal the old
per-item values (fig22_rep_qwen27_jlens.json multihop.details.heavy); the container logs REPRODUCED / NOT REPRODUCED.

Bands: HEAVY 28-59, EARLY-P 24-35, EARLY-O 24-39, LATE-P 48-59. Class means are accumulated at every layer 24-59 (the heavy layers' means are
unchanged by accumulating more layers).
Per item: answer = the loader's answer; intermediates = lens-eval-multihop's `intermediates` when the prompt is there (the loader's priority),
else probe-swap's `intermediate`. Forms (Run 22's surface_whole: w, ' w', W, ' W', lower, ' lower', upper, ' upper', single tokens only)
restricted to the lens's valid vocabulary. A forms = the answer's forms plus the scored target token; B forms = the union of every listed
intermediate's forms (none: no B set, logged; the item keeps L0 and +A_only). Canonical form: the leading-space single token when valid
(the answer: else the target token; the intermediate: else its first form). A30 / B30 = the forms plus the 30 valid tokens (forms excluded)
whose unit J vector has the largest cosine with the canonical form's unit J vector at that layer (Run 26's N-Jnn10 convention).
A_only = A30 - B30, B_only = B30 - A30, shared = A30 & B30, AB = A30 | B30. Wrong-item: A'_only / B'_only = the A_only / B_only of the item
p(i) = P[(pos(i) + s) mod |P|] in the list P of kept items with a B set, s the first shift from |P| // 2 upward (then wrapping) for which every
pair differs in answer and in intermediates (lower case) and has disjoint A forms and disjoint B forms (the pairing is logged).
Arms per band: L0, +A_only, +B_only, +AB, +A'_only, +B'_only with the zero and with the mean target; rand_raw (the old control, zero-target
norm); rand_mean (extra). Matched one-step stream (addendum): kept items whose prompt is in experiments/lw600/data/run22_items_v1.json with a
hop2_prompt_b (Run 22's H2B prompt: the intermediate named in place of its description), _cloze_fixed with the same answer, L0 and rand_raw
(and rand_mean) on every band with both targets; its class means from its own prompts (the old script's per-stream recipe).
Order: two-hop HEAVY zero (L0, rand_raw, A_only, B_only, AB, A'_only, B'_only: the primary), one-step HEAVY zero (L0, rand_raw: the addendum's
rule), two-hop HEAVY mean (7), one-step HEAVY mean, then EARLY-P, EARLY-O, LATE-P (L0 and the random control of both streams first).
Logged per condition: per-item accuracy; the removed norm over ||h|| by layer and the old script's scalar; per item whether a form of the
intermediate (and of the answer) is among the 10 selected vectors at some position and band layer (and in how many band layers, at
any position and at the final position); the best lens rank (1 = top, valid vocab)
of the intermediate's and the answer's forms at the final position after the edit at the band's first, middle and last layer (clean ranks too).
Set sizes (A_only, B_only, shared) per item and layer. No ordinary-text stream (optional in the brief; left out).
A condition is not started after cfg t_max (container time, model load included); a started one stops between batches after t_hard (marked
incomplete). Results: /lw600/run34/<model>/<stage><tag>/results.json on the volume paperA-results, saved after every condition.
"""
from __future__ import annotations

import importlib.util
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
CODE = "/root/lw600_code"
OLD_REL = "paper_A/jabl/run_fig22_replication.py"
OLD_RES_REL = "paper_A/jabl/results/fig22_rep_qwen27_jlens.json"
ITEMS22_REL = "experiments/lw600/data/run22_items_v1.json"
PATHS34 = {"old": f"{CODE}/run_fig22_replication.py", "old_res": "/root/old/fig22_rep_qwen27_jlens.json", "mh": "/root/data/lens-eval-multihop.json",
           "ps": "/root/data/probe-swap.json", "items22": "/root/lw600_items/run22_items_v1.json", "results": "/results"}
H100_USD_PER_HOUR = 4.84  # the old script's estimate (the launcher's spend command reads the billed cost)

BANDS = {"HEAVY": list(range(28, 60)), "EARLY-P": list(range(24, 36)), "EARLY-O": list(range(24, 40)), "LATE-P": list(range(48, 60))}
BAND_CODE = {"HEAVY": 2, "EARLY-P": 3, "EARLY-O": 4, "LATE-P": 5}  # HEAVY = the old script's heavy index, so rand_raw replays its seeds
STREAM_ID = {"two": 1, "one": 3}  # two-hop = the old multihop stream id 1 (the old text stream was 2)
OP_CODE = {"raw_zero": 1, "raw_mean": 2, "rand_raw": 5, "rand_mean": 7}  # the old COND_CODE for the first three
ALL_L = sorted(set(l for b in BANDS.values() for l in b))
RANK_L = {b: [ls[0], ls[len(ls) // 2], ls[-1]] for b, ls in BANDS.items()}
N_NN = 30
NB_CHUNK = 16384
SPARE_ARMS = ("A_only", "B_only", "AB", "Ap_only", "Bp_only")
ARM_LABEL = {"L0": "L0", "A_only": "+A_only", "B_only": "+B_only", "AB": "+AB", "Ap_only": "+A'_only", "Bp_only": "+B'_only",
             "rand_raw": "rand_raw", "rand_mean": "rand_mean"}
SMOKE_N = 16


def op_of(arm: str, target: str) -> str:
    if arm in ("rand_raw", "rand_mean"):
        return arm
    return "raw_zero" if target == "zero" else "raw_mean"


def cond_name(stream: str, band: str, arm: str, target: str) -> str:
    return f"{stream}|{band}|{arm}|{target}"


def run_order(smoke: bool = False) -> list:
    Z = ["L0", "rand_raw"] + list(SPARE_ARMS)
    M = ["L0", "rand_mean"] + list(SPARE_ARMS)
    out = [("two", "HEAVY", a, "zero") for a in Z]
    out += [("one", "HEAVY", "L0", "zero"), ("one", "HEAVY", "rand_raw", "zero")]
    out += [("two", "HEAVY", a, "mean") for a in M]
    out += [("one", "HEAVY", "L0", "mean"), ("one", "HEAVY", "rand_mean", "mean")]
    for band in ("EARLY-P", "EARLY-O", "LATE-P"):
        out += [("two", band, "L0", "zero"), ("two", band, "rand_raw", "zero"), ("one", band, "L0", "zero"), ("one", band, "rand_raw", "zero"),
                ("two", band, "L0", "mean"), ("two", band, "rand_mean", "mean"), ("one", band, "L0", "mean"), ("one", band, "rand_mean", "mean")]
        out += [("two", band, a, "zero") for a in SPARE_ARMS] + [("two", band, a, "mean") for a in SPARE_ARMS]
    if smoke:
        out = out[:18] + [("two", "EARLY-P", "L0", "zero"), ("one", "EARLY-P", "rand_mean", "mean"), ("two", "LATE-P", "Bp_only", "mean")]
    return [cond_name(*c) for c in out]


_OLD: dict = {}


def import_old(path: str | None = None):
    """the old script as a module, with Modal hidden (its Modal block is skipped); imported once per path"""
    p = path or (PATHS34["old"] if os.path.exists(PATHS34["old"]) else str(WS / OLD_REL))
    if p in _OLD:
        return _OLD[p]
    real = sys.modules.get("modal")
    sys.modules["modal"] = None
    try:
        spec = importlib.util.spec_from_file_location("fig22_old", p)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    finally:
        if real is not None:
            sys.modules["modal"] = real
        else:
            sys.modules.pop("modal", None)
    _OLD[p] = mod
    return mod


def surface_whole(tok, word: str) -> list:
    """Run 22's / Run 24's whole-word surface ids (w, ' w', W, ' W', lower, ' lower', upper, ' upper'; single tokens only)"""
    out = set()
    c = word[:1].upper() + word[1:]
    for v in (word, " " + word, c, " " + c, word.lower(), " " + word.lower(), word.upper(), " " + word.upper()):
        ids = tok(v, add_special_tokens=False).input_ids
        if len(ids) == 1:
            out.add(int(ids[0]))
    return sorted(out)


def lead_id(tok, word: str):
    ids = tok(" " + word, add_special_tokens=False).input_ids
    return int(ids[0]) if len(ids) == 1 else None


def answer_forms(tok, answer: str, target: int, valid) -> tuple:
    """(forms, canonical): the answer's surface forms plus the scored target token, valid only; canonical = ' answer' if single and valid,
    else the target"""
    f = sorted(set(t for t in surface_whole(tok, answer) + [int(target)] if valid(t)))
    li = lead_id(tok, answer)
    canon = li if (li is not None and valid(li)) else (int(target) if valid(int(target)) else (f[0] if f else None))
    return f, canon


def inter_forms(tok, inters: list, valid) -> tuple:
    """(forms, canonical) of the intermediates: the union of their surface forms, valid only; canonical = the first intermediate's leading-space
    token if single and valid, else the first form of the first intermediate that has one. No form: ([], None)"""
    f, canon = set(), None
    for w in inters:
        fw = [t for t in surface_whole(tok, w) if valid(t)]
        f |= set(fw)
        if canon is None:
            li = lead_id(tok, w)
            if li is not None and valid(li):
                canon = li
            elif fw:
                canon = fw[0]
    return sorted(f), canon


def choose_shift(info: list):
    """info: [{"ans", "inter", "A", "B"}] for the items of P in order. The first shift s (|P| // 2, |P| // 2 + 1, ..., |P| - 1, 1, ...,
    |P| // 2 - 1) for which every pair (i, i + s) differs in answer and intermediates (lower case) and has disjoint A and B forms.
    Returns (s, n_bad): the best shift if none is clean."""
    n = len(info)
    if n < 2:
        return None, n
    order = list(range(n // 2, n)) + list(range(1, n // 2))
    best = (None, n + 1)
    for s in order:
        if s % n == 0:
            continue
        bad = 0
        for i in range(n):
            a, b = info[i], info[(i + s) % n]
            if (a["ans"].lower() == b["ans"].lower() or {x.lower() for x in a["inter"]} & {x.lower() for x in b["inter"]}
                    or set(a["A"]) & set(b["A"]) or set(a["B"]) & set(b["B"])):
                bad += 1
        if bad == 0:
            return s, 0
        if bad < best[1]:
            best = (s, bad)
    return best


def build_sets(n_items: int, Aforms: list, Bforms: list, nnA: list, nnB: list, partner: list) -> dict:
    """per item i: nnA[i] / nnB[i] the 30 nearest ids (or None). Returns {arm: [ids per item]} plus "A30", "B30", "shared"."""
    A30 = [sorted(set(Aforms[i]) | set(nnA[i] or [])) if Aforms[i] else [] for i in range(n_items)]
    B30 = [sorted(set(Bforms[i]) | set(nnB[i] or [])) if Bforms[i] else [] for i in range(n_items)]
    out = {"A30": A30, "B30": B30}
    out["A_only"] = [sorted(set(A30[i]) - set(B30[i])) for i in range(n_items)]
    out["B_only"] = [sorted(set(B30[i]) - set(A30[i])) for i in range(n_items)]
    out["shared"] = [sorted(set(A30[i]) & set(B30[i])) for i in range(n_items)]
    out["AB"] = [sorted(set(A30[i]) | set(B30[i])) for i in range(n_items)]
    out["Ap_only"] = [list(out["A_only"][partner[i]]) if partner[i] is not None else [] for i in range(n_items)]
    out["Bp_only"] = [list(out["B_only"][partner[i]]) if partner[i] is not None else [] for i in range(n_items)]
    return out


def spare_A(A, E, has, orth_against):
    """A [N, k, D] selected unit vectors, E [N, m, D] the set's unit vectors (zero rows = padding), has [N] bool: A made orthogonal to E (the old
    _orth_against) where has, A untouched elsewhere"""
    import torch

    return torch.where(has[:, None, None], orth_against(A, E), A)


def make_edit34(ops, layer: int, k: int, mask, exclude, op: str, mu_l, cls, fo, *, seed: int = 0, stats: dict | None = None, spare=None,
                forms: dict | None = None, rank: dict | None = None, orth_against=None, pos_chunk: int = 512):
    """the old _make_edit for raw_zero / raw_mean / rand_raw (same arithmetic and random draws), plus rand_mean, sparing and logging.
    spare: (E_rows [B, m, D], has_rows [B]) or None. forms: {"A": [B, f] long, "B": [B, f] long} padded with -1 (selection log).
    rank: {"layers": set, "last": [B] long, "forms": {...}, "out": dict} (best lens rank of the forms at the final position after the edit)."""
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
        h = resid[sel[:, 0], sel[:, 1]].float()
        mu = mu_l.to(resid.device).float()[fo.to(resid.device)[sel[:, 0]], cls.to(resid.device)[sel[:, 0], sel[:, 1]]]
        delta = torch.empty_like(h)
        for s in range(0, h.shape[0], pos_chunk):
            hc = h[s : s + pos_chunk]
            mc = mu[s : s + pos_chunk]
            rows = sel[s : s + pos_chunk, 0]
            ex = exclude.to(resid.device)[sel[s : s + pos_chunk, 0], sel[s : s + pos_chunk, 1]]
            z = ops.readout(hc, layer)
            z[:, ~ops.valid] = float("-inf")
            z.scatter_(1, ex, float("-inf"))
            ids = z.topk(k, dim=-1).indices
            del z
            A = ops.atoms(layer, ids.reshape(-1)).reshape(hc.shape[0], k, -1)
            if spare is not None:
                A = spare_A(A, spare[0][rows], spare[1][rows], orth_against)
            if op == "raw_zero":
                d = interv._remove_span(hc, A)
            elif op == "raw_mean":
                d = interv._remove_span(hc - mc, A)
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
        if stats is not None:
            ratio = delta.norm(dim=-1) / h.norm(dim=-1)
            stats["old"].setdefault(layer, []).append(float(ratio.mean()))
            stats["sum"][layer] = stats["sum"].get(layer, 0.0) + float(ratio.sum())
            stats["cnt"][layer] = stats["cnt"].get(layer, 0) + int(ratio.shape[0])
        resid = resid.clone()
        resid[sel[:, 0], sel[:, 1]] -= delta.to(resid.dtype)
        if rank is not None and layer in rank["layers"]:
            rank_forms(ops, layer, resid, rank)
        return resid

    return fn


def rank_forms(ops, layer: int, resid, rank: dict) -> None:
    """best rank (1 = top, valid vocabulary) of each form set at the last real position of every row -> rank["out"][(key, layer)] [B] long
    (rows without forms get 0)"""
    import torch

    B = resid.shape[0]
    hl = resid[torch.arange(B, device=resid.device), rank["last"].to(resid.device)].float()
    z = ops.readout(hl, layer)
    z[:, ~ops.valid] = float("-inf")
    for key, F in rank["forms"].items():
        Fd = F.to(z.device)
        zf = z.gather(1, Fd.clamp_min(0))
        zf = torch.where(Fd >= 0, zf, torch.full_like(zf, float("inf")))  # padding: nothing is above +inf, rank 0 + 1 -> masked by min below
        cnt = (z[:, None, :] > zf[:, :, None]).sum(-1) + 1  # [B, f]
        cnt = torch.where(Fd >= 0, cnt, torch.full_like(cnt, 1 << 30))
        best = cnt.min(1).values
        best = torch.where((Fd >= 0).any(1), best, torch.zeros_like(best))
        rank["out"][(key, layer)] = best.cpu()


def rank_observer(ops, layer: int, rank: dict):
    def fn(resid):
        rank_forms(ops, layer, resid, rank)
        return resid

    return fn


def _run34(model_key: str, stage: str, cfg: dict, hf_vol, res_vol) -> dict:
    import numpy as np
    import torch
    import transformers
    from jsp.ctx import token_batches
    from jsp.exps import common as C
    from jsp.exps import stage2 as S2
    from jsp.lens import LensOps
    from jsp.lm import LM

    torch.set_grad_enabled(False)
    t_start = time.time()
    OLD = import_old(cfg.get("old_path"))
    spec = OLD.MODELS[model_key]
    smoke = stage == "smoke"
    tag = str(cfg.get("tag", ""))
    t_max = float(cfg.get("t_max", 420))
    t_hard = float(cfg.get("t_hard", t_max + 50))
    keep_all = bool(cfg.get("test_keep_all"))
    if keep_all and stage == "run":
        raise RuntimeError("test_keep_all is a CPU-test flag; it is refused for stage run")
    paths = dict(PATHS34, **(cfg.get("paths") or {}))
    out_path = Path(paths["results"]) / "lw600" / "run34" / model_key / f"{stage}{tag}" / "results.json"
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
    wd = None
    if cfg.get("load_kill"):  # budget watchdog: end the container if loading the model and the lens takes longer than load_kill s
        import threading

        def _kill():
            print(f"load watchdog: model load exceeded {cfg['load_kill']}s, exiting", flush=True)
            os._exit(3)

        wd = threading.Timer(float(cfg["load_kill"]), _kill)
        wd.daemon = True
        wd.start()
    lm = LM(spec["model_id"])
    lens, lens_rev = OLD._load_lens(*spec["jlens"])
    if wd is not None:
        wd.cancel()
    t_load = time.time() - t_start
    ops = LensOps(lm, lens, cache_layers=len(ALL_L) + 2)
    avail = set(int(x) for x in ops.layers)
    if any(l not in avail for l in ALL_L):
        raise RuntimeError(f"lens has no Jacobian at layers {[l for l in ALL_L if l not in avail]}")
    dev, D, tok = lm.device, lm.d_model, lm.tok
    K, EK = OLD.K, OLD.EK
    valid_np = ops.valid.cpu().numpy()

    def valid(t: int) -> bool:
        return 0 <= int(t) < len(valid_np) and bool(valid_np[int(t)])

    result = {"lw600": "run34_probe", "model_key": model_key, "model_id": spec["model_id"], "lens_rev": lens_rev, "stage": stage, "tag": tag, "cfg": cfg,
              "t_max": t_max, "t_hard": t_hard, "load_s": t_load, "d_model": int(D), "n_layers": int(lm.n_layers), "k": K, "ek": EK,
              "lens_layers": [min(avail), max(avail), len(avail)], "bands": BANDS, "rank_layers": RANK_L, "n_nn": N_NN, "test_keep_all": keep_all,
              "order": None, "conds": {}, "skipped": [], "errors": {}, "log": log_lines, "seconds": {},
              "versions": {"torch": torch.__version__, "transformers": transformers.__version__}}

    def save(final: bool = False) -> None:
        result["wall_s"] = time.time() - t_start
        result["usd_est"] = result["wall_s"] / 3600 * H100_USD_PER_HOUR
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = out_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(result, default=lambda o: o.item() if hasattr(o, "item") else (o.tolist() if hasattr(o, "tolist") else str(o))))
        os.replace(tmp, out_path)
        try:
            res_vol.commit()
        except Exception as e:  # noqa: BLE001
            print(f"res_vol.commit failed: {e!r}", flush=True)

    log(f"loaded {spec['model_id']} and lens {lens_rev} in {t_load:.0f}s; lens layers {min(avail)}-{max(avail)}")

    # ---------------------------------------------------------------- items: the old loader, _cloze_fixed and clean-correct filter (same batching)
    if cfg.get("paths"):  # CPU test: the old loader reads /root/data; point its open() at the local files
        import builtins

        remap = {"/root/data/lens-eval-multihop.json": paths["mh"], "/root/data/probe-swap.json": paths["ps"]}
        OLD._load_anthropic_items.__globals__["open"] = lambda p, *a, **k: builtins.open(remap.get(p, p), *a, **k)
    raw = OLD._load_anthropic_items()
    mh = json.load(open(paths["mh"]))["items"]
    ps = json.load(open(paths["ps"]))["items"]
    inter_mh = {it["prompt"].strip(): list(it.get("intermediates") or []) for it in mh}
    inter_ps = {it["prompt"].strip(): ([it["intermediate"]] if it.get("intermediate") else []) for it in ps}
    cands = []
    for it in raw:
        fed, tid = OLD._cloze_fixed(lm, it["prompt"], it["answer"])
        k_ = it["prompt"].strip()
        inter = inter_mh[k_] if k_ in inter_mh else inter_ps.get(k_, [])
        cands.append({**it, "fed": fed, "target": int(tid), "inter": inter, "inter_ps": inter_ps.get(k_)})
    if smoke:
        cands = cands[: int(cfg.get("smoke_n", SMOKE_N))]
    ok_clean = [False] * len(cands)
    for bidx in token_batches(lm, [c["fed"] for c in cands], max_tokens=12000, max_rows=64):
        b = lm.encode([cands[i]["fed"] for i in bidx])
        pred = lm.next_logits(b)[0].float().argmax(-1).tolist()
        for p, i in zip(pred, bidx):
            ok_clean[i] = (p == cands[i]["target"])
        del b
    if keep_all:
        log(f"TEST FLAG test_keep_all: every candidate is kept (clean-correct {sum(ok_clean)} of {len(cands)})")
        ok_clean = [True] * len(cands)
    kept = [c for c, ok in zip(cands, ok_clean) if ok]
    n = len(kept)
    log(f"multihop clean-correct {n}/{len(cands)}")

    # forms, canonical tokens, wrong-item pairing
    for it in kept:
        it["A"], it["A_canon"] = answer_forms(tok, it["answer"], it["target"], valid)
        it["B"], it["B_canon"] = inter_forms(tok, it["inter"], valid)
    P = [i for i in range(n) if kept[i]["B"]]
    s_shift, n_bad = choose_shift([{"ans": kept[i]["answer"], "inter": kept[i]["inter"], "A": kept[i]["A"], "B": kept[i]["B"]} for i in P])
    partner = [None] * n
    pair_bad = []
    if s_shift is not None:
        for j, i in enumerate(P):
            partner[i] = P[(j + s_shift) % len(P)]
            a, b = kept[i], kept[partner[i]]
            if (a["answer"].lower() == b["answer"].lower() or {x.lower() for x in a["inter"]} & {x.lower() for x in b["inter"]}
                    or set(a["A"]) & set(b["A"]) or set(a["B"]) & set(b["B"])):
                pair_bad.append(i)
    log(f"items: {n} kept, {len(P)} with a B set, {n - len(P)} without; wrong-item shift {s_shift} over {len(P)} ({n_bad} bad pairs)")

    # one-step prompts (Run 22's H2B)
    it22 = {x["prompt"].strip(): x for x in json.load(open(paths["items22"]))["items"] if x.get("prompt")}
    one_rows = []  # kept index per one-step row
    for i, it in enumerate(kept):
        x = it22.get(it["prompt"].strip())
        it["one"] = None
        if x is not None and x.get("hop2_prompt_b") and x.get("answer") == it["answer"]:
            fed1, tid1 = OLD._cloze_fixed(lm, x["hop2_prompt_b"], it["answer"])
            it["one"] = {"prompt": x["hop2_prompt_b"], "fed": fed1, "target": int(tid1), "same_target": int(tid1) == it["target"],
                         "bridge22": x.get("bridge")}
            one_rows.append(i)
        elif x is not None:
            it["one_skip"] = "no hop2_prompt_b or a different answer"

    # ---------------------------------------------------------------- 30 nearest J vectors of every canonical form at every layer 24-59
    t0 = time.time()
    keys = {}
    for it in kept:
        for w in ("A", "B"):
            if it[w] and it[f"{w}_canon"] is not None:
                keys.setdefault((int(it[f"{w}_canon"]), tuple(it[w])), None)
    keys = sorted(keys)
    NN = {}
    if keys:
        ct = torch.as_tensor([k_[0] for k_ in keys], device=dev)
        vmask = ops.valid.to(dev)
        for l in ALL_L:
            norms = ops.atom_norms(l)
            Jl = ops.J(l)
            Y = (((ops.W[ct].float() * ops.g) @ Jl) @ Jl.T) / norms[ct][:, None]
            cos = torch.empty(len(keys), ops.V, device=dev, dtype=torch.float32)
            for s in range(0, ops.V, NB_CHUNK):
                Wv = ops.W[s : s + NB_CHUNK].float() * ops.g
                cos[:, s : s + NB_CHUNK] = (Y @ Wv.T) / norms[s : s + NB_CHUNK][None, :]
                del Wv
            sc_ = cos[torch.arange(len(keys), device=dev), ct]
            if float((sc_ - 1).abs().max()) > 1e-3:
                raise RuntimeError(f"self cosine check failed at layer {l}: {float((sc_ - 1).abs().max())}")
            cos[:, ~vmask] = float("-inf")
            for r, k_ in enumerate(keys):
                c = cos[r]
                c[torch.as_tensor(list(k_[1]), device=dev)] = float("-inf")
                v, ii = c.topk(N_NN)
                NN[(k_, l)] = (ii.tolist(), float(v[-1]))
            del cos, Y
    result["seconds"]["neighbours"] = time.time() - t0
    SETS = {}
    for l in ALL_L:
        nnA = [NN[((int(it["A_canon"]), tuple(it["A"])), l)][0] if it["A"] else None for it in kept]
        nnB = [NN[((int(it["B_canon"]), tuple(it["B"])), l)][0] if it["B"] else None for it in kept]
        SETS[l] = build_sets(n, [it["A"] for it in kept], [it["B"] for it in kept], nnA, nnB, partner)
    result["items"] = [{"id": it["id"], "answer": it["answer"], "inter": it["inter"], "inter_ps": it["inter_ps"], "target": it["target"],
                        "target_str": tok.decode([it["target"]]), "fed_tail": it["fed"][-70:], "A_ids": it["A"], "A_forms": [tok.decode([t]) for t in it["A"]],
                        "A_canon": tok.decode([it["A_canon"]]) if it["A_canon"] is not None else None, "B_ids": it["B"],
                        "B_forms": [tok.decode([t]) for t in it["B"]], "B_canon": tok.decode([it["B_canon"]]) if it["B_canon"] is not None else None,
                        "has_B": bool(it["B"]), "partner": partner[i], "partner_id": kept[partner[i]]["id"] if partner[i] is not None else None,
                        "pair_bad": i in pair_bad, "one": it["one"], "one_skip": it.get("one_skip"),
                        "A_only_only_target": bool(it["A"] == [it["target"]] and not surface_whole(tok, it["answer"]))} for i, it in enumerate(kept)]
    result["pairing"] = {"shift": s_shift, "n_P": len(P), "n_bad": n_bad, "bad_items": pair_bad}
    result["set_sizes"] = {w: {str(l): [len(x) for x in SETS[l][w]] for l in ALL_L} for w in ("A_only", "B_only", "shared", "A30", "B30")}
    result["nn30_cos"] = {f"{tok.decode([k_[0]])}|{len(k_[1])}": {str(l): round(NN[(k_, l)][1], 4) for l in (ALL_L[0], 44, ALL_L[-1])} for k_ in keys}
    result["overlap"] = {"Bform_in_A30": {str(l): [bool(set(it["B"]) & set(SETS[l]["A30"][i])) for i, it in enumerate(kept)] for l in ALL_L},
                         "Aform_in_B30": {str(l): [bool(set(it["A"]) & set(SETS[l]["B30"][i])) for i, it in enumerate(kept)] for l in ALL_L}}
    log(f"neighbour sets at {len(ALL_L)} layers for {len(keys)} canonical forms ({result['seconds']['neighbours']:.0f}s); "
        f"A_only mean {np.mean([np.mean(v) for v in result['set_sizes']['A_only'].values()]):.1f}, B_only mean "
        f"{np.mean([np.mean([x for x, it in zip(v, kept) if it['B']] or [0]) for v in result['set_sizes']['B_only'].values()]):.1f}, shared mean "
        f"{np.mean([np.mean([x for x, it in zip(v, kept) if it['B']] or [0]) for v in result['set_sizes']['shared'].values()]):.2f}")
    save()

    # ---------------------------------------------------------------- streams: batches, class means (every layer 24-59), clean pass, clean ranks
    def forms_tensor(lists: list):
        f = max(1, max((len(x) for x in lists), default=1))
        F = torch.full((len(lists), f), -1, dtype=torch.long, device=dev)
        for r, x in enumerate(lists):
            if x:
                F[r, : len(x)] = torch.as_tensor(x, device=dev)
        return F

    def prep_stream(name: str, prompts: list, row_item: list, tgt: list) -> dict:
        n_ = len(prompts)
        if n_ == 0:
            return {"name": name, "n": 0, "prompts": [], "row_item": [], "tgt": [], "MU": {}, "batches": [], "clean_ok": [], "rank_clean": {}, "sizes": []}
        fold = np.arange(n_) % 2
        acc = {l: torch.zeros(6, D, dtype=torch.float64, device=dev) for l in ALL_L}
        cnt = torch.zeros(6, dtype=torch.float64, device=dev)
        for idx in token_batches(lm, prompts, max_tokens=12000, max_rows=64):
            b = lm.encode([prompts[i] for i in idx])
            attn = b.attn.bool()
            cls = OLD._position_classes(attn)
            W = OLD._class_onehot(cls, torch.as_tensor(fold[idx], device=dev))
            cnt += W.sum((0, 1)).double()
            lm.run(b, edits=[(l, OLD._class_observer(l, W, acc)) for l in ALL_L])
            del b
        MU = {l: (s / cnt[:, None]).float().reshape(2, 3, -1) for l, s in acc.items()}
        del acc
        batches = []
        pred_clean = [None] * n_
        rank_clean = {}
        for bi, bidx in enumerate(token_batches(lm, prompts, max_tokens=12000, max_rows=64)):
            b = lm.encode([prompts[i] for i in bidx])
            attn = b.attn.bool()
            cls = OLD._position_classes(attn)
            fo = torch.as_tensor(1 - fold[bidx], device=dev)
            ex = C.clean_top_tokens(lm, b, EK)
            items_b = [row_item[i] for i in bidx]
            FA = forms_tensor([kept[j]["A"] for j in items_b])
            FB = forms_tensor([kept[j]["B"] for j in items_b])
            rk = {"layers": set(l for ls in RANK_L.values() for l in ls), "last": b.last, "forms": {"A": FA, "B": FB}, "out": {}}
            lg = lm.next_logits(b, edits=[(l, rank_observer(ops, l, rk)) for l in sorted(rk["layers"])])[0].float()
            for pos_in_b, i in enumerate(bidx):
                pred_clean[i] = int(lg[pos_in_b].argmax(-1))
            for (key, l), v in rk["out"].items():
                rank_clean.setdefault(key, {}).setdefault(str(l), [None] * n_)
                for pos_in_b, i in enumerate(bidx):
                    rank_clean[key][str(l)][i] = int(v[pos_in_b]) if int(v[pos_in_b]) > 0 else None
            batches.append({"bi": bi, "bidx": bidx, "b": b, "attn": attn, "cls": cls, "fo": fo, "ex": ex, "items": items_b, "FA": FA, "FB": FB})
        clean_ok = [int(pred_clean[i] == tgt[i]) for i in range(n_)]
        return {"name": name, "n": n_, "prompts": prompts, "row_item": row_item, "tgt": tgt, "MU": MU, "batches": batches, "clean_ok": clean_ok,
                "rank_clean": rank_clean, "sizes": [len(x["bidx"]) for x in batches]}

    t0 = time.time()
    ST = {"two": prep_stream("two", [it["fed"] for it in kept], list(range(n)), [it["target"] for it in kept])}
    ST["one"] = prep_stream("one", [kept[i]["one"]["fed"] for i in one_rows], one_rows, [kept[i]["one"]["target"] for i in one_rows])
    for i, j in enumerate(one_rows):
        kept[j]["one"]["clean_ok"] = ST["one"]["clean_ok"][i]
        result["items"][j]["one"]["clean_ok"] = ST["one"]["clean_ok"][i]
    result["streams"] = {k_: {"n": v["n"], "row_item": v["row_item"], "tgt": v["tgt"], "clean_ok": v["clean_ok"], "batch_sizes": v["sizes"],
                              "rank_clean": v["rank_clean"]} for k_, v in ST.items()}
    result["seconds"]["streams"] = time.time() - t0
    n_one_both = sum(1 for i, j in enumerate(one_rows) if ST["one"]["clean_ok"][i])
    log(f"streams: two-hop {n} rows in batches {ST['two']['sizes']} (clean re-check {sum(ST['two']['clean_ok'])}/{n}); one-step {len(one_rows)} rows "
        f"({sum(1 for j in one_rows if not kept[j]['one']['same_target'])} with a different target token), clean-correct on both {n_one_both} "
        f"({time.time() - t0:.0f}s)")
    save()

    # ---------------------------------------------------------------- old per-item values (the HEAVY anchor), checked as the conditions finish
    try:
        old = json.load(open(paths["old_res"]))["multihop"]["details"]["heavy"]
    except Exception as e:  # noqa: BLE001
        old = None
        log(f"old results not readable: {e!r}")
    ANCHOR = {"two|HEAVY|L0|zero": "raw_zero", "two|HEAVY|L0|mean": "raw_mean", "two|HEAVY|rand_raw|zero": "rand_raw"}

    # ---------------------------------------------------------------- conditions
    def run_cond(cname: str) -> None:
        stream, band, arm, target = cname.split("|")
        S = ST[stream]
        layers = BANDS[band]
        op = op_of(arm, target)
        t_c = time.time()
        rec = {"vals": [None] * S["n"], "complete": True, "op": op}
        st = {"old": {}, "sum": {}, "cnt": {}, "sel": {"A": {}, "B": {}}}
        selrow = {"A": [0] * S["n"], "B": [0] * S["n"]}
        sellay = {"A": [0] * S["n"], "B": [0] * S["n"]}  # band layers with a form selected at some position
        selfinlay = {"A": [0] * S["n"], "B": [0] * S["n"]}  # band layers with a form selected at the final position
        ranks = {}
        rem_w, rem_s = 0, 0.0
        for B_ in S["batches"]:
            if time.time() - t_start > t_hard:
                rec["complete"] = False
                result["skipped"].append([cname, f"t_hard before batch {B_['bi']}"])
                break
            nb = len(B_["bidx"])
            for key in ("A", "B"):
                st["sel"][key] = {l: torch.zeros(nb, dtype=torch.long, device=dev) for l in layers}
            selfin = {key: {l: torch.zeros(nb, dtype=torch.long, device=dev) for l in layers} for key in ("A", "B")}
            st_b = {"old": {}, "sum": {}, "cnt": {}, "sel": st["sel"], "selfin": selfin, "last": B_["b"].last}
            rk = {"layers": set(RANK_L[band]), "last": B_["b"].last, "forms": {"A": B_["FA"], "B": B_["FB"]}, "out": {}}
            sd = S2._jab_seed(0, STREAM_ID[stream] * 10 + BAND_CODE[band], B_["bi"], OP_CODE[op])
            eds = []
            for l in layers:
                spare = None
                if arm in SPARE_ARMS:
                    lists = [SETS[l][arm][j] for j in B_["items"]]
                    m_ = max(1, max(len(x) for x in lists))
                    E = torch.zeros(nb, m_, D, device=dev, dtype=torch.float32)
                    flat = [t for x in lists for t in x]
                    if flat:
                        at = ops.atoms(l, flat)
                        o_ = 0
                        for r, x in enumerate(lists):
                            if x:
                                E[r, : len(x)] = at[o_ : o_ + len(x)]
                                o_ += len(x)
                    spare = (E, torch.as_tensor([bool(x) for x in lists], device=dev))
                eds.append((l, make_edit34(ops, l, K, B_["attn"], B_["ex"], op, S["MU"][l], B_["cls"], B_["fo"], seed=sd, stats=st_b, spare=spare,
                                           forms={"A": B_["FA"], "B": B_["FB"]}, rank=rk, orth_against=OLD._orth_against)))
            lg = lm.next_logits(B_["b"], edits=eds)[0].float()
            pred = lg.argmax(-1)
            for pos_in_b, i in enumerate(B_["bidx"]):
                rec["vals"][i] = int(int(pred[pos_in_b]) == int(S["tgt"][i]))
            for key in ("A", "B"):
                tot = sum(st["sel"][key][l] for l in layers).cpu().tolist()
                nl = sum((st["sel"][key][l] > 0).long() for l in layers).cpu().tolist()
                nf = sum((selfin[key][l] > 0).long() for l in layers).cpu().tolist()
                for pos_in_b, i in enumerate(B_["bidx"]):
                    selrow[key][i] = int(tot[pos_in_b] > 0)
                    sellay[key][i] = int(nl[pos_in_b])
                    selfinlay[key][i] = int(nf[pos_in_b])
            for (key, l), v in rk["out"].items():
                ranks.setdefault(key, {}).setdefault(str(l), [None] * S["n"])
                for pos_in_b, i in enumerate(B_["bidx"]):
                    ranks[key][str(l)][i] = int(v[pos_in_b]) if int(v[pos_in_b]) > 0 else None
            if st_b["old"]:
                rem_val = float(np.mean([float(np.mean(v)) for v in st_b["old"].values() if v]))
                rem_s += rem_val * nb
                rem_w += nb
            for l in layers:
                st["sum"][l] = st["sum"].get(l, 0.0) + st_b["sum"].get(l, 0.0)
                st["cnt"][l] = st["cnt"].get(l, 0) + st_b["cnt"].get(l, 0)
            del eds, lg
        done_v = [v for v in rec["vals"] if v is not None]
        rec["acc"] = float(np.mean(done_v)) if done_v else None
        rec["n_done"] = len(done_v)
        rec["removed_old"] = rem_s / rem_w if rem_w else None
        rec["rem_layer"] = {str(l): (st["sum"][l] / st["cnt"][l]) if st["cnt"].get(l) else None for l in layers}
        rec["selA"] = selrow["A"]
        rec["selB"] = [selrow["B"][i] if kept[S["row_item"][i]]["B"] else None for i in range(S["n"])]
        rec["rank"] = ranks
        rec["sel_layers"] = sellay
        rec["sel_final_layers"] = selfinlay
        rec["secs"] = time.time() - t_c
        result["conds"][cname] = rec
        msg = f"{cname}: acc {rec['acc'] if rec['acc'] is None else round(rec['acc'], 4)} (n {rec['n_done']}), removed {rec['removed_old'] if rec['removed_old'] is None else round(rec['removed_old'], 5)}"
        sb = [x for x in rec["selB"] if x is not None]
        msg += f", B form selected in {np.mean(sb) if sb else float('nan'):.2f} of items"
        if cname in ANCHOR and old is not None and stream == "two":
            ov = old[ANCHOR[cname]]["vals"]
            same = len(ov) == len(rec["vals"]) and all(a == b for a, b in zip(ov, rec["vals"]))
            nd = sum(1 for a, b in zip(ov, rec["vals"]) if a != b) if len(ov) == len(rec["vals"]) else None
            rec["anchor"] = {"old_mode": ANCHOR[cname], "old_acc": float(np.mean(ov)), "same_items": same, "n_diff": nd,
                             "old_removed": old[ANCHOR[cname]].get("removed")}
            msg += f" | anchor old {ANCHOR[cname]} {np.mean(ov):.4f}: {'REPRODUCED' if same else f'NOT REPRODUCED ({nd} items differ)'}"
        log(msg + f" ({rec['secs']:.1f}s)")
        save()

    order = cfg.get("conds") or run_order(smoke)
    result["order"] = order
    for cname in order:
        if time.time() - t_start > t_max:
            result["skipped"].append([cname, "t_max"])
            continue
        try:
            run_cond(cname)
        except Exception as e:  # noqa: BLE001
            import traceback

            result["errors"][cname] = traceback.format_exc()[-3000:]
            log(f"{cname}: ERROR {type(e).__name__}: {str(e)[:300]}")
            save()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    if result["skipped"]:
        log(f"skipped {len(result['skipped'])}: first {result['skipped'][:3]}")
    result["done"] = True
    save(final=True)
    log(f"saved {out_path}, wall {result['wall_s'] / 60:.1f} min, usd est {result['usd_est']:.2f}")
    return json.loads(json.dumps(result, default=lambda o: o.item() if hasattr(o, "item") else (o.tolist() if hasattr(o, "tolist") else str(o))))


# ======================================================================================================= Modal app (the old script's and Run 29b's image)
MODAL_TIMEOUT_S = 540
STARTUP_TIMEOUT_S = 90
if modal is not None:
    app = modal.App(os.environ.get("LW600_APP34", "lw600-r34"))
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
        .pip_install("wordfreq==3.1.1")
        .env({"HF_HOME": "/cache/hf", "TOKENIZERS_PARALLELISM": "false", "PYTHONPATH": "/root/src"})
        .add_local_dir(str(V1 / "src" / "jsp"), "/root/src/jsp")
        .add_local_file(str(V1 / "src" / "jsp" / "data" / "lens-eval-multihop.json"), PATHS34["mh"])
        .add_local_file(str(V1 / "src" / "jsp" / "data" / "probe-swap.json"), PATHS34["ps"])
        .add_local_file(str(WS / OLD_REL), PATHS34["old"])
        .add_local_file(str(WS / OLD_RES_REL), PATHS34["old_res"])
        .add_local_file(str(WS / ITEMS22_REL), PATHS34["items22"])
    )
    SECRETS = [modal.Secret.from_name("huggingface-secret")]

    @app.function(image=image, gpu="H100", volumes={"/cache": hf_vol, "/results": res_vol}, secrets=SECRETS,
                  timeout=MODAL_TIMEOUT_S, startup_timeout=STARTUP_TIMEOUT_S, memory=98304, cpu=8, scaledown_window=2)
    def run34(model_key: str, stage: str, cfg_json: str = "{}") -> dict:
        """Run 34: the paper's top-10 ablation with answer / intermediate sparing on four bands, plus the matched one-step stream (one container)"""
        return _run34(model_key, stage, json.loads(cfg_json or "{}"), hf_vol, res_vol)
