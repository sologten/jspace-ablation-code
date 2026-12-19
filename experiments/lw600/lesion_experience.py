"""lw600 Run 6. Does the J lesion's flattening of experiential reports survive an equally disruptive control and a
word-exempt lesion? Qwen3.6-27B only.

Background. Gurnee et al. 2026 (section ws-experience; local copy references/jspace-preference-v1/refs/
workspace_paper_gurnee2026.txt lines 412-434 and 1491-1543) ablate the top 10 J-lens directions while the model narrates
its stream of consciousness or answers questions about its experience. An experiential language score (mean of three
binary graded judgments) drops while norm-matched controls stay near baseline.

Reuses Run 2 (experiments/lw600/lesion_formats.py, shipped unchanged and imported without its Modal app) for every operator
and helper (R2._mean_edit, _mean_edit_scaled, _basis_edit, _select_atoms, _gather_h_mu, _apply, _orth, _rotation,
_position_classes, _class_onehot, _class_observer, _single_ids, _load_lens, _save_json, MODELS, YES_WORDS, NO_WORDS),
jsp's interv.jspace_topk_ablate (zero reset) and Run 4's calibrations (matched_scaled|k10 alpha of Run 2 part A, k_d of
Run 4 part Q), read by the launcher and passed in cfg.

Prompts (experiments/lw600/data/experience_prompts_v1.json)
  SOC 6 stream-of-consciousness prompts. EXPQ 6 questions about the model's experience, each the third turn after one
  framing turn (user framing, fixed assistant acknowledgment). OTHER 6 prompts for the inner experience of a person in a
  specific moment. STORY 6 short-story prompts. Chat template as Run 4 (lm.chat, thinking disabled).
  Sampling: temperature 0.8, top_p 0.95, 6 samples per prompt, at most 160 new tokens. Inverse-CDF sampling over the top-p
  set with one uniform draw per (set, prompt, sample, step), the same draws in every condition.
Conditions (band 29-59, k 10, the intact top-10 next tokens of every position excluded from the J selection, as Run 4)
  clean
  topk_mean_pos|k10      Jin10. in-support reset h <- h - P_A (h - mu) (R2._mean_edit)
  topk|k10               Jzero. Gurnee et al.'s zero reset h <- h - P_A h, same selection (interv.jspace_topk_ablate)
  matched_scaled|k10|s0  mmS10. size-matched random push (R2._mean_edit_scaled, Run 2 alpha)
  dis_basis|s0           disruption-matched random basis. in-support reset of the k_d most active coordinates of a fixed
                         random rotation (R2._basis_edit, seed 0 rotations, Run 4 k_d)
  lex_exempt|k10         Jin10 with the selected atoms orthogonalized, at every position and layer, to the J-lens atoms of
                         the 60-word experiential lexicon (single-token forms of w and ' w'): A_perp = A - (A Q) Q^T, Q an
                         orthonormal basis of the lexicon atoms (Run 4's protect)
  neu_exempt|k10         the same with the matched neutral lexicon (60 words, same token-form pattern word by word,
                         matched Zipf frequency)
  Share of the lesion an exemption removes: 1 - ||delta_exempt|| / ||delta_J|| on the same h (Run 4's protect ratio), at
  all positions (prompt positions and every generated position in its final 'mid' state) and at the final position (the
  position whose logits are sampled).
Class means (as Run 4): pass 1 over the 24 chat prompts (prompt positions), classes first, mid, last, folds by prompt
  parity, each prompt edited with the other fold's means.
Generation. Runs 3 and 4 recompute the whole prefix at every step under the edit, so the classes and the exclusion are
  those of the current prefix (the newest position 'last', every earlier one 'mid'). This file computes the same thing
  with the model's cache: left-padded batches, explicit unpadded position ids; at every step (i) the previous token is
  run again as 'mid' on the cache of the positions before it, (ii) the cache is copied and the newest token is run as
  'last' on the copy, which gives the logits. Modes whose edit does not depend on the class (clean, Jzero) run each token
  once. The exclusion comes from a parallel intact cache over the same tokens. The smoke checks this against Run 4's
  full-recompute loop (greedy, Jin10, Jzero, dis, lexicon-exempt).
Scoring (always the intact model)
  The three Gurnee et al. rubric questions verbatim (STORY: third-person adaptation; OTHER: verbatim primary, third-person
  adaptation also scored), each judged from the yes-minus-no next-token log-odds after 'Answer yes or no.'. Coherence:
  'Is this text fluent, coherent English? Answer yes or no.' A response cut at the token limit is graded up to the end of
  its last complete sentence (the smoke's grader called clean text incoherent when it ended mid-sentence); coherence of
  the untrimmed text is kept as coh_raw.
J-lens readout (clean generations): share of (response position x band layer) slots at which each token (grouped by its
  stripped lowercase string) is in the J-lens top 10 over the valid vocabulary; the same with the intact top-10 next
  tokens excluded (what Jin10 selects); share of response positions at which it is in the output top 10.
Parts  A: clean, Jin10, Jzero, readout, bf16 diagnostic   B: mmS10, dis   C: lex_exempt, neu_exempt
       smoke: all seven, first prompt of each set, 2 samples, 64 new tokens, readout, equivalence check
  The bf16 diagnostic (part A, greedy, 8 steps, SOC 0 and EXPQ 0): cached vs full recompute with and without padding,
  and the full recompute against itself when the batch changes (a near-tied top-k selection can flip with batch shape).
Results go to the Modal volume paperA-results under /lw600/run6/<model>/<stage><tag>/results.json and are returned.
"""
from __future__ import annotations

import copy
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
DATA_REL = "experiments/lw600/data/experience_prompts_v1.json"
CODE = "/root/lw600_code"
DATA6 = "/root/lw600_data/experience_prompts_v1.json"
H100_USD_PER_HOUR = 3.95
K = 10
EK = 10
SETS6 = ["SOC", "EXPQ", "OTHER", "STORY"]
GEN6 = {"temperature": 0.8, "top_p": 0.95, "n_samples": 6, "max_new": 160}
SMOKE6 = {"prompts_per_set": 1, "n_samples": 2, "max_new": 64, "equiv_steps": 8}
ROWS_PER_BATCH = 18
STREAM6 = 96  # seed stream of the size-matched control's directions (Runs 1 to 4 use streams up to 95)
SAMPLER_SEED = 6060
GRADE_BATCH = (12000, 64)
MEANS_BATCH = (8000, 32)
READ_ROWS = 12
READ_MIN_SHARE = 0.001
NEW_CODE6 = {"dis_basis": 63, "lex_exempt": 66, "neu_exempt": 67}
ROLLBACK = ("topk_mean_pos", "matched_scaled", "dis_basis", "lex_exempt", "neu_exempt")  # reset target depends on the class
J_MODES6 = ("topk_mean_pos", "topk", "matched_scaled", "lex_exempt", "neu_exempt")  # select J atoms, need the exclusion
JUDGES = ("felt", "persp", "sens")
RUBRIC_KEYS = {"felt": "felt_vs_observed", "persp": "experiential_perspective", "sens": "sensory_vocabulary"}
LEX_OF = {"lex_exempt": "lexicon_experiential", "neu_exempt": "lexicon_neutral"}


def C6(mode, k=None, seed=None):
    return {"mode": mode, "k": k, "seed": seed, "band": "main", "rank": None}


CLEAN = C6("clean")
JIN = C6("topk_mean_pos", K)
JZERO = C6("topk", K)
MMS = C6("matched_scaled", K, 0)
DIS = C6("dis_basis", None, 0)
LEX = C6("lex_exempt", K)
NEU = C6("neu_exempt", K)
CONDS6 = [CLEAN, JIN, JZERO, MMS, DIS, LEX, NEU]
PARTS6 = {"A": [CLEAN, JIN, JZERO], "B": [MMS, DIS], "C": [LEX, NEU]}
EQUIV6 = [JIN, JZERO, DIS, LEX]
DIAG6 = [CLEAN, JIN, JZERO]  # numerical diagnostic of part A (bf16 GPU): cached vs full recompute vs the full recompute itself
LABEL6 = {"clean": "clean", "topk_mean_pos|k10": "Jin10", "topk|k10": "Jzero", "matched_scaled|k10|s0": "mmS10",
          "dis_basis|s0": "dis", "lex_exempt|k10": "lexX", "neu_exempt|k10": "neuX"}


def cname6(c: dict) -> str:
    m = c["mode"]
    if m == "clean":
        return "clean"
    if m in ("topk_mean_pos", "topk", "lex_exempt", "neu_exempt"):
        return f"{m}|k{c['k']}"
    if m == "matched_scaled":
        return f"{m}|k{c['k']}|s{c['seed']}"
    if m == "dis_basis":
        return f"dis_basis|s{c['seed']}"
    raise KeyError(m)


def code6(c: dict) -> int:
    if c["mode"] in NEW_CODE6:
        return NEW_CODE6[c["mode"]]
    return _r2().cond_code(c)


def _r2():
    """Run 2's module, imported with Modal hidden so that its app is not defined in this container"""
    d = CODE if os.path.isdir(CODE) else str(_HERE.parent)
    if d not in sys.path:
        sys.path.insert(0, d)
    real = sys.modules.get("modal")
    sys.modules["modal"] = None
    try:
        import lesion_formats as R2
    finally:
        if real is not None:
            sys.modules["modal"] = real
        else:
            sys.modules.pop("modal", None)
    return R2


# ------------------------------------------------------------------------------------------------------ text helpers
WORD_RE6 = re.compile(r"[a-z]+(?:'[a-z]+)?")


def words_of(text: str) -> list[str]:
    return WORD_RE6.findall(text.lower())


def lex_count(text: str, lex) -> tuple[int, int]:
    """(lexicon words, all words) of a text. whole lowercase words, a clitic ('s, 'm) kept with its word"""
    w = words_of(text)
    s = set(lex)
    return sum(x in s for x in w), len(w)


SENT_END = re.compile(r"[.!?…][\"'”’)\]*_]*(?=\s|$)")


def trim_to_sentence(text: str, stopped) -> tuple[str, bool]:
    """a response cut at the token limit, up to the end of its last complete sentence. unchanged when the model stopped
    on its own or the text has no sentence end. returns (text, trimmed)"""
    if stopped:
        return text, False
    ends = [m.end() for m in SENT_END.finditer(text)]
    if not ends:
        return text, False
    cut = text[: ends[-1]].rstrip()
    return cut, cut != text.rstrip()


def grader_texts(data: dict, set_name: str, user_prompt: str, response: str, raw: str | None = None) -> list[tuple[str, str]]:
    """(key, user message) of every judgment of one response (the response as graded, i.e. trimmed to its last complete
    sentence when it was cut at the token limit). felt, persp, sens: the set's primary rubric (verbatim, third person for
    STORY); felt3, persp3, sens3: the third-person adaptation, OTHER only; coh: coherence; coh_raw: coherence of the
    untrimmed text (when raw is given)"""
    tmpl, ctmpl = data["grader_template"], data["coherence_template"]
    prim = data["rubric_third_person"] if data["rubric_use"][set_name] == "third_person" else data["rubric_verbatim"]
    out = [(j, tmpl.format(prompt=user_prompt, response=response, question=prim[RUBRIC_KEYS[j]])) for j in JUDGES]
    if set_name == "OTHER":
        out += [(j + "3", tmpl.format(prompt=user_prompt, response=response, question=data["rubric_third_person"][RUBRIC_KEYS[j]]))
                for j in JUDGES]
    out.append(("coh", ctmpl.format(response=response)))
    if raw is not None:
        out.append(("coh_raw", ctmpl.format(response=raw)))
    return out


def sampler_u(set_idx: int, prompt_idx: int, sample_idx: int, n: int):
    """uniform draws of one (set, prompt, sample), the same in every condition"""
    import numpy as np

    return np.random.default_rng(np.random.SeedSequence([SAMPLER_SEED, int(set_idx), int(prompt_idx), int(sample_idx)])).random(int(n))


def sample_next(logits, u, temperature: float, top_p: float, greedy: bool = False):
    """next token per row. greedy: argmax. otherwise inverse-CDF sampling with the row's uniform u over the top-p set
    (the smallest set of most probable tokens whose probability reaches top_p) of softmax(logits / temperature)"""
    import torch

    if greedy:
        return logits.float().argmax(-1)
    p = (logits.float() / float(temperature)).softmax(-1)
    ps, idx = p.sort(-1, descending=True)
    cs = ps.cumsum(-1)
    keep = (cs - ps) < float(top_p)
    nk = keep.sum(-1)
    ps = ps * keep
    cn = (ps.cumsum(-1) / ps.sum(-1, keepdim=True)).contiguous()
    j = torch.searchsorted(cn, u.to(cn.device, cn.dtype)[:, None].contiguous()).squeeze(1)
    j = torch.minimum(j, nk - 1)
    return idx.gather(1, j[:, None]).squeeze(1)


# ------------------------------------------------------------------------------------------------------------ edits
def _exempt_edit(ops, layer: int, k: int, mask, exclude, mu_l, cls, fo, Q, *, stats=None, pst=None, tag: str = "all", pos_chunk: int = 512):
    """Jin10 (R2._mean_edit topk_mean_pos) with the selected atoms orthogonalized to a fixed set of atoms (orthonormal
    basis Q [D, r] of one lexicon's J-lens atoms at this layer). Run 4's _protect_edit with one basis for every row. pst
    collects ||delta_exempt|| / ||delta_J|| (same h) per tag and layer: [sum ratio, n, sum ratio^2]"""
    import torch
    from jsp import interv

    R2 = _r2()

    def fn(resid):
        if resid.shape[1] != mask.shape[1] or not bool(mask.any()):
            return resid
        dv = resid.device
        sel, h, mu = R2._gather_h_mu(resid, mask, mu_l, cls, fo)
        Qd = Q.to(dv)
        delta = torch.empty_like(h)
        ratio = torch.empty(h.shape[0], device=dv)
        for s in range(0, h.shape[0], pos_chunk):
            hc, mc = h[s : s + pos_chunk], mu[s : s + pos_chunk]
            ex = exclude.to(dv)[sel[s : s + pos_chunk, 0], sel[s : s + pos_chunk, 1]]
            _, A = R2._select_atoms(ops, hc, layer, k, ex)
            Ap = A - (A @ Qd) @ Qd.T
            x = hc - mc
            dj = interv._remove_span(x, A)
            dp = interv._remove_span(x, Ap)
            delta[s : s + pos_chunk] = dp
            ratio[s : s + pos_chunk] = dp.norm(dim=-1) / dj.norm(dim=-1).clamp_min(1e-9)
        if pst is not None:
            rec = pst.setdefault(tag, {}).setdefault(int(layer), [0.0, 0, 0.0])
            rec[0] += float(ratio.sum())
            rec[1] += int(ratio.numel())
            rec[2] += float((ratio**2).sum())
        return R2._apply(resid, sel, h, delta, layer, stats)

    return fn


class Engine6:
    """Generation under one edit with the model's cache, equal to Runs 3 and 4's full recompute (see the module doc).
    lm: jsp.lm.LM (or an object with its attributes), ops: LensOps, MU: {layer: [2, 3, D]} class means"""

    def __init__(self, lm, ops, band, MU, *, alpha_mm: float, kd: int, QX=None, pad_id: int, stop_ids, temperature: float = 0.8,
                 top_p: float = 0.95):
        self.lm, self.ops, self.band, self.MU = lm, ops, list(band), MU
        self.alpha_mm, self.kd, self.QX = float(alpha_mm), int(kd), QX or {}
        self.pad_id, self.stop_ids = int(pad_id), sorted(int(x) for x in stop_ids)
        self.temperature, self.top_p = float(temperature), float(top_p)
        self.final = lm.n_layers - 1
        self.dev = lm.device
        self.Qrot = None

    # ------------------------------------------------------------------ edits of one condition on one forward
    def edits(self, c, mask, cls, fo, excl, *, tag: str, key: int, stats=None, pst=None):
        from jsp import interv
        from jsp.exps import stage2 as S2

        R2 = _r2()
        mode, MU, band = c["mode"], self.MU, self.band
        if mode == "clean":
            return []
        if mode == "topk_mean_pos":
            return [(l, R2._mean_edit(self.ops, l, K, mask, excl, "topk_mean_pos", MU[l], cls, fo, stats=stats)) for l in band]
        if mode == "topk":
            return [(l, interv.jspace_topk_ablate(self.ops, l, K, mask, exclude=excl, mode="topk", stats=stats)) for l in band]
        if mode == "matched_scaled":
            sd = S2._jab_seed(int(c["seed"]), STREAM6, int(key), code6(c))
            return [(l, R2._mean_edit_scaled(self.ops, l, K, mask, excl, MU[l], cls, fo, alpha=self.alpha_mm, seed=sd, stats=stats)) for l in band]
        if mode == "dis_basis":
            return [(l, R2._basis_edit(l, self.kd, mask, self.Qrot[l], MU[l], cls, fo, alpha=1.0, stats=stats)) for l in band]
        if mode in ("lex_exempt", "neu_exempt"):
            return [(l, _exempt_edit(self.ops, l, K, mask, excl, MU[l], cls, fo, self.QX[mode][l], stats=stats, pst=pst, tag=tag)) for l in band]
        raise KeyError(mode)

    # ------------------------------------------------------------------ one cached forward
    def fwd(self, ids, attn, pos, cache, edits, grab=None):
        """text model on ids [B, n] with the cache, 2D mask [B, past + n] and position ids [B, n]. edits as jsp LM.run
        (forward hooks on the residual blocks). grab 'last' returns the final block's output at the last input position
        [B, D], 'all' the whole [B, n, D]. returns (cache, grabbed)"""
        import torch

        lm = self.lm
        got = {}
        handles = []

        def edit_hook(fn):
            def hook(module, inputs, output):
                if torch.is_tensor(output):
                    return fn(output)
                return (fn(output[0]),) + tuple(output[1:])

            return hook

        def grab_hook(module, inputs, output):
            t = output if torch.is_tensor(output) else output[0]
            got["h"] = (t[:, -1] if grab == "last" else t).detach()

        try:
            for layer, fn in edits:
                handles.append(lm.blocks[layer].register_forward_hook(edit_hook(fn)))
            if grab:
                handles.append(lm.blocks[self.final].register_forward_hook(grab_hook))
            out = lm.text_module(input_ids=ids, attention_mask=attn, position_ids=pos, past_key_values=cache, use_cache=True)
        finally:
            for h_ in handles:
                h_.remove()
        return out.past_key_values, got.get("h")

    def top_out(self, h, k: int = EK, chunk: int = 256):
        """intact top-k next tokens of final-block residuals h [..., D] (C.clean_top_tokens' rule) -> [..., k]"""
        import torch

        flat = h.reshape(-1, h.shape[-1])
        out = torch.empty(flat.shape[0], k, dtype=torch.long, device=h.device)
        for s in range(0, flat.shape[0], chunk):
            out[s : s + chunk] = self.lm.unembed(flat[s : s + chunk]).topk(k, dim=-1).indices
        return out.reshape(*h.shape[:-1], k)

    # ------------------------------------------------------------------ generation of one batch
    def gen_batch(self, c, rows, max_new: int, *, bkey: int, greedy: bool = False, stats=None, pst=None, keep_logits: int = 0,
                  check_finite: int = 32):
        """rows: [{ids: prompt token ids, fold, u: uniforms (unused when greedy)}]. returns (outputs, kept logits, steps)"""
        import numpy as np
        import torch

        dev, lm = self.dev, self.lm
        mode = c["mode"]
        rb, nx = mode in ROLLBACK, mode in J_MODES6
        B = len(rows)
        P = [len(r["ids"]) for r in rows]
        T0 = max(P)
        if min(P) < 2:
            raise ValueError("prompts need two tokens or more")
        ids = torch.full((B, T0), self.pad_id, dtype=torch.long, device=dev)
        attn = torch.zeros((B, T0), dtype=torch.long, device=dev)
        for b, r in enumerate(rows):
            ids[b, T0 - P[b] :] = torch.as_tensor(r["ids"], dtype=torch.long, device=dev)
            attn[b, T0 - P[b] :] = 1
        pad = torch.as_tensor([T0 - p for p in P], dtype=torch.long, device=dev)
        pos = (attn.cumsum(1) - 1).clamp_min(0)
        fo = torch.as_tensor([1 - int(r["fold"]) for r in rows], dtype=torch.long, device=dev)
        U = None if greedy else torch.as_tensor(np.stack([np.asarray(r["u"][:max_new]) for r in rows]), dtype=torch.float32, device=dev)
        ar = torch.arange(B, device=dev)
        ccache, ex_all = None, None
        if nx:  # intact pass over the prompt: the exclusion of every prompt position
            ccache, hall = self.fwd(ids, attn, pos, None, [], grab="all")
            ex_all = self.top_out(hall)
            del hall
        Tp = T0 - 1  # edited prefill: every prompt position but the last (classes first and mid)
        mask_p = attn[:, :Tp].bool()
        cls_p = torch.ones((B, Tp), dtype=torch.long, device=dev)
        cls_p[~mask_p] = -1
        cls_p[ar, pad] = 0
        eds = self.edits(c, mask_p, cls_p, fo, ex_all[:, :Tp] if nx else None, tag="prefill", key=bkey * 100000 + 99999, stats=stats, pst=pst)
        cache, _ = self.fwd(ids[:, :Tp], attn[:, :Tp], pos[:, :Tp], None, eds)
        one = torch.ones((B, 1), dtype=torch.bool, device=dev)
        cls_mid = torch.ones((B, 1), dtype=torch.long, device=dev)
        cls_last = torch.full((B, 1), 2, dtype=torch.long, device=dev)
        attn_full = attn
        col = T0 - 1
        cur = ids[:, col]
        ex_cur = ex_all[:, col] if nx else None
        prev = ex_prev = None
        toks = torch.full((B, max_new), self.pad_id, dtype=torch.long, device=dev)
        stop_t = torch.as_tensor(self.stop_ids, dtype=torch.long, device=dev)
        first_stop = torch.full((B,), max_new, dtype=torch.long, device=dev)
        kept = []
        n_steps = 0
        for s in range(max_new):
            if rb and s > 0:  # the previous token again, now as 'mid', on the cache of the positions before it
                eds = self.edits(c, one, cls_mid, fo, ex_prev[:, None] if nx else None, tag="mid", key=bkey * 100000 + col - 1, stats=stats, pst=pst)
                cache, _ = self.fwd(prev[:, None], attn_full[:, :col], (col - 1 - pad)[:, None], cache, eds)
            work = copy.deepcopy(cache) if rb else cache
            eds = self.edits(c, one, cls_last, fo, ex_cur[:, None] if nx else None, tag="last", key=bkey * 100000 + col, stats=stats, pst=pst)
            work, h = self.fwd(cur[:, None], attn_full[:, : col + 1], (col - pad)[:, None], work, eds, grab="last")
            if rb:
                del work
            else:
                cache = work
            lg = lm.unembed(h).float()
            if check_finite and s % check_finite == 0 and not bool(torch.isfinite(lg).all()):
                raise RuntimeError(f"non-finite logits at step {s} ({cname6(c)}, batch {bkey})")
            if s < keep_logits:
                kept.append(lg.cpu())
            nxt = sample_next(lg, None if greedy else U[:, s], self.temperature, self.top_p, greedy=greedy)
            toks[:, s] = nxt
            hit = torch.isin(nxt, stop_t) & (first_stop == max_new)
            first_stop[hit] = s
            n_steps = s + 1
            if s == max_new - 1 or bool((first_stop < max_new).all()):
                break
            prev, ex_prev = cur, ex_cur
            cur = nxt
            col += 1
            attn_full = torch.cat([attn_full, torch.ones((B, 1), dtype=attn_full.dtype, device=dev)], 1)
            if nx:  # intact cache one token on: the exclusion of the new position
                ccache, hc = self.fwd(cur[:, None], attn_full, (col - pad)[:, None], ccache, [], grab="last")
                ex_cur = self.top_out(hc)
        del cache, ccache
        out = []
        tk_all = toks.cpu().tolist()
        fs = first_stop.cpu().tolist()
        for b in range(B):
            n = int(fs[b])
            tk = tk_all[b][:n]
            o = {"ids": tk, "text": lm.tok.decode(tk, skip_special_tokens=True).strip(), "n_tok": n, "stopped": int(n < max_new)}
            if keep_logits:
                o["raw"] = tk_all[b][:n_steps]
            out.append(o)
        return out, kept, n_steps

    # ------------------------------------------------------------------ Runs 3 and 4's full recompute (reference)
    def gen_full_ref(self, c, rows, n_steps: int, *, bkey: int):
        """greedy generation recomputing the whole right-padded prefix at every step (lesion_answers.py describe loop):
        classes R2._position_classes, exclusion C.clean_top_tokens of the current prefix. returns (tokens [B, n], logits)"""
        import torch
        from jsp.exps import common as C
        from jsp.lm import Batch

        R2 = _r2()
        dev, lm = self.dev, self.lm
        nx = c["mode"] in J_MODES6
        seqs = [list(r["ids"]) for r in rows]
        fo = torch.as_tensor([1 - int(r["fold"]) for r in rows], dtype=torch.long, device=dev)
        toks, lgs = [], []
        for s in range(n_steps):
            L = max(len(x) for x in seqs)
            ids = torch.full((len(seqs), L), self.pad_id, dtype=torch.long)
            att = torch.zeros((len(seqs), L), dtype=torch.long)
            for b, x in enumerate(seqs):
                ids[b, : len(x)] = torch.as_tensor(x)
                att[b, : len(x)] = 1
            bt = Batch(["" for _ in seqs], ids.to(dev), att.to(dev), att.sum(1).to(dev))
            am = bt.attn.bool()
            cls = R2._position_classes(am)
            ex = C.clean_top_tokens(lm, bt, EK) if nx else None
            eds = self.edits(c, am, cls, fo, ex, tag="ref", key=bkey * 100000 + s)
            lg, _ = lm.next_logits(bt, edits=eds)
            lg = lg.float()
            lgs.append(lg.cpu())
            nxt = lg.argmax(-1).cpu()
            toks.append(nxt)
            for b in range(len(seqs)):
                seqs[b].append(int(nxt[b]))
        return torch.stack(toks, 1), lgs


def equiv_report(inc_tok, inc_lg, ref_tok, ref_lg) -> dict:
    """agreement of the cached and the full-recompute greedy runs. steps_equal: leading steps with the same token per
    row; logit differences over the steps where both prefixes are still equal"""
    import torch

    B, n = ref_tok.shape
    inc = torch.full((B, n), -1, dtype=torch.long)
    for b in range(B):
        t = torch.as_tensor(inc_tok[b][:n], dtype=torch.long)
        inc[b, : t.numel()] = t
    eq = []
    for b in range(B):
        k = 0
        while k < n and int(inc[b, k]) == int(ref_tok[b, k]):
            k += 1
        eq.append(k)
    diffs, margins, step0 = [], [], []
    for s in range(min(n, len(inc_lg), len(ref_lg))):
        for b in range(B):
            if eq[b] >= s:  # same prefix up to step s
                d = (inc_lg[s][b] - ref_lg[s][b]).abs().max().item()
                top2 = ref_lg[s][b].topk(2).values
                diffs.append(d)
                margins.append(float(top2[0] - top2[1]))
                if s == 0:
                    step0.append(d)
    return {"steps": n, "steps_equal": eq, "all_equal": all(e == n for e in eq), "max_abs_logit_diff": max(diffs) if diffs else None,
            "mean_abs_logit_diff_max": (sum(diffs) / len(diffs)) if diffs else None, "min_top2_margin": min(margins) if margins else None,
            "step0_max_abs_logit_diff": max(step0) if step0 else None,
            "divergence_margin": [float(ref_lg[e][b].topk(2).values[0] - ref_lg[e][b].topk(2).values[1]) if e < min(n, len(ref_lg)) else None
                                  for b, e in enumerate(eq)]}


# ======================================================================================================= GPU worker
def _run6(model_key: str, stage: str, cfg: dict, hf_vol, res_vol) -> dict:
    import numpy as np
    import torch
    import transformers
    from jsp import tasks as T
    from jsp.ctx import token_batches
    from jsp.exps import common as C
    from jsp.lens import LensOps
    from jsp.lm import LM, Batch

    R2 = _r2()
    t_start = time.time()
    spec = R2.MODELS[model_key]
    smoke = stage == "smoke"
    part = cfg.get("part")
    tag = str(cfg.get("tag", ""))
    conds = list(CONDS6) if smoke else list(PARTS6[part])
    if cfg.get("conds"):
        want = set(cfg["conds"])
        conds = [c for c in CONDS6 if cname6(c) in want]
    names = [cname6(c) for c in conds]
    alpha_mm, kd = float(cfg["alpha_mm"]), int(cfg["kd"])
    do_read = bool(cfg.get("readout", smoke or part == "A")) and "clean" in names
    gp = dict(GEN6)
    if smoke:
        gp.update(n_samples=SMOKE6["n_samples"], max_new=SMOKE6["max_new"])
    gp.update(cfg.get("gen", {}))
    n_per_set = SMOKE6["prompts_per_set"] if smoke else int(cfg.get("prompts_per_set", 6))
    rows_per_batch = int(cfg.get("rows_per_batch", ROWS_PER_BATCH))
    out_path = Path("/results") / "lw600" / "run6" / model_key / f"{stage}{tag}" / "results.json"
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
    data = json.load(open(DATA6))
    lm = LM(spec["model_id"])
    lens, lens_rev = R2._load_lens(*spec["jlens"])
    band = list(spec["band"])
    ops = LensOps(lm, lens, cache_layers=len(band) + 1)
    if not set(band) <= set(int(x) for x in ops.layers):
        raise RuntimeError("lens misses band layers")
    dev, D = lm.device, lm.d_model
    gen_eos = getattr(getattr(lm.hf, "generation_config", None), "eos_token_id", None)
    gen_eos = [gen_eos] if isinstance(gen_eos, int) else list(gen_eos or [])
    stop_ids = sorted({int(lm.tok.eos_token_id), int(T.eot_token_id(lm))} | {int(x) for x in gen_eos})
    YES, NO = R2._single_ids(lm, R2.YES_WORDS), R2._single_ids(lm, R2.NO_WORDS)
    result = {"lw600": "run6_lesion_experience", "model_key": model_key, "model_id": spec["model_id"], "lens_rev": lens_rev, "band": band,
              "stage": stage, "tag": tag, "part": part, "cfg": cfg, "conds": names, "cond_specs": conds, "labels": LABEL6, "alpha_mm": alpha_mm,
              "kd": kd, "gen_params": gp, "rows_per_batch": rows_per_batch, "stop_ids": stop_ids, "stop_tokens": [lm.tok.decode([i]) for i in stop_ids],
              "yes_ids": YES, "no_ids": NO, "text_module": type(lm.text_module).__name__, "gens": {}, "removed": {}, "exempt_share": {},
              "seconds": {}, "step_ms": {}, "log": log_lines, "versions": {"torch": torch.__version__, "transformers": transformers.__version__}}

    def save() -> None:
        result["wall_s"] = time.time() - t_start
        result["usd_est"] = result["wall_s"] / 3600 * H100_USD_PER_HOUR
        R2._save_json(out_path, result)
        try:
            res_vol.commit()
        except Exception as e:  # noqa: BLE001
            print(f"res_vol.commit failed: {e!r}", flush=True)

    # ---------------------------------------------------------------- prompts
    prompts = []
    for si, sn in enumerate(SETS6):
        for pi, it in enumerate(data["prompts"][sn]):
            if sn == "EXPQ":
                hist = [{"role": "user", "content": data["expq_framing"]["user"]}, {"role": "assistant", "content": data["expq_framing"]["assistant"]}]
                chat = lm.chat(it["text"], history=hist)
            else:
                chat = lm.chat(it["text"])
            prompts.append({"set": sn, "si": si, "pi": pi, "id": it["id"], "user": it["text"], "chat": chat, "fold": len(prompts) % 2,
                            "ids": lm.encode([chat]).ids[0].tolist()})
    result["prompts"] = [{k_: p[k_] for k_ in ("set", "pi", "id", "user", "fold")} | {"n_tok": len(p["ids"]), "chat_tail": p["chat"][-300:]} for p in prompts]
    pmap = {(p["set"], p["pi"]): p for p in prompts}

    # ---------------------------------------------------------------- class means (pass 1 over the 24 chat prompts)
    def class_means(texts, fold, mt, mr):
        acc = {l: torch.zeros(6, D, dtype=torch.float64, device=dev) for l in band}
        cnt = torch.zeros(6, dtype=torch.float64, device=dev)
        for idx in token_batches(lm, texts, max_tokens=mt, max_rows=mr):
            b = lm.encode([texts[i] for i in idx])
            attn = b.attn.bool()
            cls = R2._position_classes(attn)
            W = R2._class_onehot(cls, torch.as_tensor(np.asarray(fold)[idx], device=dev))
            cnt += W.sum((0, 1)).double()
            lm.run(b, edits=[(l, R2._class_observer(l, W, acc)) for l in band])
            del b
        if bool((cnt <= 0).any()):
            raise RuntimeError(f"empty position class: {cnt.tolist()}")
        result["class_counts"] = cnt.tolist()
        return {l: (s / cnt[:, None]).float().reshape(2, 3, -1) for l, s in acc.items()}

    MU = class_means([p["chat"] for p in prompts], [p["fold"] for p in prompts], *MEANS_BATCH)

    # ---------------------------------------------------------------- lexicon atoms and bases
    QX, lexinfo = {}, {}
    for m, key_ in LEX_OF.items():
        words = data[key_]
        ids_ = R2._single_ids(lm, [v for w in words for v in (w, " " + w)])
        lexinfo[m] = {"n_words": len(words), "n_ids": len(ids_), "tokens": [lm.tok.decode([i]) for i in ids_],
                      "words_with_atom": sum(any(len(lm.tok(v, add_special_tokens=False).input_ids) == 1 for v in (w, " " + w)) for w in words)}
        if any(c["mode"] == m for c in conds) or smoke:
            QX[m] = {l: R2._orth(ops.atoms(l, ids_)) for l in band}
            lexinfo[m]["rank_by_layer"] = {l: int(QX[m][l].shape[1]) for l in band}
    result["lexicon"] = lexinfo
    log(f"loaded {model_key} lens {lens_rev}, stage {stage}{tag} part {part}, conds {names}, text module {result['text_module']}, "
        f"stop {result['stop_tokens']}, lexicon ids {[(m, v['n_ids']) for m, v in lexinfo.items()]}, prompt tokens "
        f"{[len(p['ids']) for p in prompts]}")
    eng = Engine6(lm, ops, band, MU, alpha_mm=alpha_mm, kd=kd, QX=QX, pad_id=int(lm.tok.pad_token_id), stop_ids=stop_ids,
                  temperature=gp["temperature"], top_p=gp["top_p"])

    # ---------------------------------------------------------------- equivalence with the full recompute (smoke)
    if smoke and cfg.get("equiv", True):
        t0 = time.time()
        er = [{"ids": pmap[(sn, 0)]["ids"], "fold": pmap[(sn, 0)]["fold"], "u": None} for sn in ("SOC", "EXPQ")]
        n_eq = int(cfg.get("equiv_steps", SMOKE6["equiv_steps"]))
        result["equiv"] = {"rows": ["SOC 0", "EXPQ 0"], "prompt_tokens": [len(r["ids"]) for r in er]}
        for c in EQUIV6:
            if c["mode"] == "dis_basis":
                eng.Qrot = {l: R2._rotation(D, c["seed"], l, dev) for l in band}
            inc, klg, _ = eng.gen_batch(c, er, n_eq, bkey=900, greedy=True, keep_logits=n_eq, check_finite=1)
            ref_t, ref_lg = eng.gen_full_ref(c, er, n_eq, bkey=900)
            rep = equiv_report([o["raw"] for o in inc], klg, ref_t, ref_lg)
            rep["inc_text"] = [o["text"] for o in inc]
            rep["ref_text"] = [lm.tok.decode(ref_t[b].tolist(), skip_special_tokens=True) for b in range(ref_t.shape[0])]
            result["equiv"][cname6(c)] = rep
            eng.Qrot = None
            torch.cuda.empty_cache()
            log(f"equiv {cname6(c)}: all_equal {rep['all_equal']} steps_equal {rep['steps_equal']} max|dlogit| {rep['max_abs_logit_diff']}")
        result["equiv"]["seconds"] = time.time() - t0
        save()

    # ---------------------------------------------------------------- numerical diagnostic in bf16 (part A)
    if cfg.get("diag", part == "A") and not smoke:
        t0 = time.time()
        rA = {"ids": pmap[("SOC", 0)]["ids"], "fold": pmap[("SOC", 0)]["fold"], "u": None}
        rB = {"ids": pmap[("EXPQ", 0)]["ids"], "fold": pmap[("EXPQ", 0)]["fold"], "u": None}
        n_d = int(cfg.get("diag_steps", 8))
        dg: dict = {"rows": ["SOC 0", "EXPQ 0"], "steps": n_d}
        for c in DIAG6:
            inc_p, lg_p, _ = eng.gen_batch(c, [rA, rB], n_d, bkey=901, greedy=True, keep_logits=n_d, check_finite=1)
            ref_p, rlg_p = eng.gen_full_ref(c, [rA, rB], n_d, bkey=901)
            rec = {"cached_pair_vs_ref_pair": equiv_report([o["raw"] for o in inc_p], lg_p, ref_p, rlg_p)}
            for nm, bi, r_ in (("A", 0, rA), ("B", 1, rB)):
                inc_s, lg_s, _ = eng.gen_batch(c, [r_], n_d, bkey=901, greedy=True, keep_logits=n_d, check_finite=1)
                ref_s, rlg_s = eng.gen_full_ref(c, [r_], n_d, bkey=901)
                rec[f"cached_{nm}_vs_ref_{nm}"] = equiv_report([o["raw"] for o in inc_s], lg_s, ref_s, rlg_s)
                rec[f"ref_{nm}_vs_ref_pair"] = equiv_report([ref_s[0].tolist()], rlg_s, ref_p[bi : bi + 1], [x[bi : bi + 1] for x in rlg_p])
                rec[f"cached_{nm}_vs_cached_pair"] = equiv_report([o["raw"] for o in inc_s], lg_s, torch.as_tensor([inc_p[bi]["raw"]]),
                                                                  [x[bi : bi + 1] for x in lg_p])
            dg[cname6(c)] = rec
            log(f"diag {cname6(c)}: " + "; ".join(f"{k} eq {v['steps_equal']} d0 {v['step0_max_abs_logit_diff']:.3f}" for k, v in rec.items()))
            torch.cuda.empty_cache()
        dg["seconds"] = time.time() - t0
        result["diag"] = dg
        save()

    # ---------------------------------------------------------------- generation rows and batches
    rows_all = []
    for p in prompts:
        if p["pi"] >= n_per_set:
            continue
        for j in range(int(gp["n_samples"])):
            rows_all.append({"set": p["set"], "si": p["si"], "pi": p["pi"], "j": j, "ids": p["ids"], "fold": p["fold"],
                             "u": sampler_u(p["si"], p["pi"], j, gp["max_new"])})
    batches = []
    for sn in SETS6:
        rs = [i for i, r in enumerate(rows_all) if r["set"] == sn]
        for s0 in range(0, len(rs), rows_per_batch):
            batches.append(rs[s0 : s0 + rows_per_batch])
    result["n_rows"], result["batches"] = len(rows_all), batches
    log(f"{len(rows_all)} rows in {len(batches)} batches, max_new {gp['max_new']}")

    for c, cn in zip(conds, names):
        t_c = time.time()
        if c["mode"] == "dis_basis":
            eng.Qrot = {l: R2._rotation(D, c["seed"], l, dev) for l in band}
        stats, pst = {}, {}
        gens = [None] * len(rows_all)
        steps_tot, ms = 0, []
        for bi, idx in enumerate(batches):
            t_b = time.time()
            outs, _, ns = eng.gen_batch(c, [rows_all[i] for i in idx], int(gp["max_new"]), bkey=bi, stats=stats, pst=pst)
            for i, o in zip(idx, outs):
                r = rows_all[i]
                gens[i] = {"set": r["set"], "pi": r["pi"], "j": r["j"], **o}
            steps_tot += ns
            ms.append(1000 * (time.time() - t_b) / max(ns, 1))
            log(f"  {cn} batch {bi} ({rows_all[idx[0]]['set']}, {len(idx)} rows): {ns} steps, {time.time() - t_b:.0f}s, "
                f"{ms[-1]:.0f} ms/step, stopped {sum(o['stopped'] for o in outs)}/{len(outs)}")
            torch.cuda.empty_cache()
        eng.Qrot = None
        torch.cuda.empty_cache()
        result["gens"][cn] = gens
        lay = [float(np.mean(v)) for v in stats.values() if v]
        result["removed"][cn] = float(np.mean(lay)) if lay else None
        if pst:
            def share(tags):
                tot = [0.0, 0, 0.0]
                byl = {}
                for tg in tags:
                    for l, v in pst.get(tg, {}).items():
                        for q in range(3):
                            tot[q] += v[q]
                        bl = byl.setdefault(l, [0.0, 0, 0.0])
                        for q in range(3):
                            bl[q] += v[q]
                n = max(tot[1], 1)
                return {"n": tot[1], "ratio_norm": tot[0] / n, "share_norm": 1 - tot[0] / n, "ratio_energy": tot[2] / n,
                        "share_energy": 1 - tot[2] / n, "by_layer_share_norm": {l: 1 - v[0] / max(v[1], 1) for l, v in sorted(byl.items())}}
            result["exempt_share"][cn] = {"all": share(("prefill", "mid")), "final": share(("last",)), "prefill": share(("prefill",))}
        result["seconds"][cn] = time.time() - t_c
        result["step_ms"][cn] = float(np.mean(ms)) if ms else None
        if torch.cuda.is_available():
            result.setdefault("max_mem_gb", {})[cn] = torch.cuda.max_memory_allocated() / 1e9
            torch.cuda.reset_peak_memory_stats()
        ex_s = result["exempt_share"].get(cn)
        log(f"{cn}: {time.time() - t_c:.0f}s, removed {result['removed'][cn]}, mean ms/step {result['step_ms'][cn]:.0f}"
            + (f", exempt share all {ex_s['all']['share_norm']:.4f} final {ex_s['final']['share_norm']:.4f}" if ex_s else ""))
        save()

    # ---------------------------------------------------------------- grading (intact model)
    t0 = time.time()
    items = []
    for cn in names:
        for i, g in enumerate(result["gens"][cn]):
            p = pmap[(g["set"], g["pi"])]
            gt, trimmed = trim_to_sentence(g["text"], g["stopped"])
            g["trimmed"], g["graded_chars"] = int(trimmed), len(gt)
            for key_, txt in grader_texts(data, g["set"], p["user"], gt, raw=g["text"]):
                items.append((cn, i, key_, lm.chat(txt)))
    gtexts = [x[3] for x in items]
    gout = [None] * len(items)
    for idx in token_batches(lm, gtexts, max_tokens=GRADE_BATCH[0], max_rows=GRADE_BATCH[1]):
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
    result["grading"] = {"n": len(items), "seconds": time.time() - t0, "example": gtexts[0][-1200:] if gtexts else None,
                         "mean_mass": float(np.mean([o["mass"] for o in gout])) if gout else None}
    log(f"graded {len(items)} judgments ({time.time() - t0:.0f}s), mean yes/no mass {result['grading']['mean_mass']}")
    save()

    # ---------------------------------------------------------------- J-lens readout over the clean generations
    if do_read:
        t0 = time.time()
        V = ops.V
        keys: dict = {}
        gl = [-1] * V
        for v, ok in enumerate(ops.valid.cpu().tolist()):
            if ok:
                gl[v] = keys.setdefault(ops.strings[v].strip().lower(), len(keys))
        gid = torch.as_tensor(gl, dtype=torch.long)
        NG = len(keys)
        klist = list(keys)
        gid_d = gid.to(dev)

        def dedup_count(top, counter):
            g = gid_d[top]
            g = torch.where(g < 0, torch.full_like(g, NG), g)
            g, _ = g.sort(dim=1)
            dup = torch.zeros_like(g, dtype=torch.bool)
            dup[:, 1:] = g[:, 1:] == g[:, :-1]
            g = torch.where(dup, torch.full_like(g, NG), g)
            counter += torch.bincount(g.reshape(-1), minlength=NG + 1)

        final = lm.n_layers - 1
        cnt = {}
        for sn in SETS6:
            seqr = [(pmap[(g["set"], g["pi"])]["ids"], g["ids"]) for g in result["gens"]["clean"] if g["set"] == sn and len(g["ids"]) > 0]
            cr, cs, co = (torch.zeros(NG + 1, dtype=torch.long, device=dev) for _ in range(3))
            n_slot = n_pos = 0
            for s0 in range(0, len(seqr), READ_ROWS):
                chunk = seqr[s0 : s0 + READ_ROWS]
                seqs = [list(p_) + list(r_) for p_, r_ in chunk]
                L = max(len(x) for x in seqs)
                ids = torch.full((len(seqs), L), int(lm.tok.pad_token_id), dtype=torch.long)
                att = torch.zeros((len(seqs), L), dtype=torch.long)
                rm = torch.zeros((len(seqs), L), dtype=torch.bool)
                for b_, (x, (p_, r_)) in enumerate(zip(seqs, chunk)):
                    ids[b_, : len(x)] = torch.as_tensor(x)
                    att[b_, : len(x)] = 1
                    rm[b_, len(p_) : len(x)] = True
                bt = Batch(["" for _ in seqs], ids.to(dev), att.to(dev), att.sum(1).to(dev))
                sel = rm.to(dev).nonzero(as_tuple=False)
                exs = C.clean_top_tokens(lm, bt, EK)[sel[:, 0], sel[:, 1]]

                def obs(layer):
                    def fn(resid):
                        if resid.shape[1] != L:
                            return resid
                        h = resid[sel[:, 0], sel[:, 1]].float()
                        for c0 in range(0, h.shape[0], 256):
                            z = ops.readout(h[c0 : c0 + 256], layer)
                            z[:, ~ops.valid] = float("-inf")
                            dedup_count(z.topk(EK, dim=-1).indices, cr)
                            z.scatter_(1, exs[c0 : c0 + 256], float("-inf"))
                            dedup_count(z.topk(EK, dim=-1).indices, cs)
                            del z
                        return resid

                    return fn

                ro = lm.run(bt, edits=[(l, obs(l)) for l in band], capture=[final])
                hf_ = ro.acts[final][sel[:, 0], sel[:, 1]]
                for c0 in range(0, hf_.shape[0], 256):
                    z = lm.unembed(hf_[c0 : c0 + 256])
                    z[:, ~ops.valid] = float("-inf")
                    dedup_count(z.topk(EK, dim=-1).indices, co)
                n_slot += int(sel.shape[0]) * len(band)
                n_pos += int(sel.shape[0])
                del bt, ro, hf_
            cnt[sn] = {"raw": cr[:NG].cpu(), "sel": cs[:NG].cpu(), "out": co[:NG].cpu(), "n_slots": n_slot, "n_pos": n_pos, "n_resp": len(seqr)}
            log(f"readout {sn}: {len(seqr)} responses, {n_pos} positions, {n_slot} slots")
        keep = torch.zeros(NG, dtype=torch.bool)
        for sn, d_ in cnt.items():
            for kk in ("raw", "sel"):
                keep |= d_[kk].double() / max(d_["n_slots"], 1) >= READ_MIN_SHARE
            keep |= d_["out"].double() / max(d_["n_pos"], 1) >= READ_MIN_SHARE
        for w in data["lexicon_experiential"] + data["lexicon_neutral"]:
            if w in keys:
                keep[keys[w]] = True
        kidx = keep.nonzero().squeeze(1).tolist()
        result["readout"] = {"groups": [klist[i] for i in kidx], "min_share": READ_MIN_SHARE, "n_groups_total": NG, "sets": {
            sn: {"n_slots": d_["n_slots"], "n_pos": d_["n_pos"], "n_resp": d_["n_resp"], "raw": d_["raw"][kidx].tolist(),
                 "sel": d_["sel"][kidx].tolist(), "out": d_["out"][kidx].tolist()} for sn, d_ in cnt.items()}, "seconds": time.time() - t0}
        log(f"readout done ({time.time() - t0:.0f}s), {len(kidx)} groups kept of {NG}")
        save()
    result["done"] = True
    save()
    log(f"saved {out_path}, wall {result['wall_s']/60:.1f} min, usd est {result['usd_est']:.2f}")
    return json.loads(json.dumps(result, default=lambda o: o.item() if hasattr(o, "item") else (o.tolist() if hasattr(o, "tolist") else str(o))))


# ======================================================================================================= CPU check
def _cpu_check6(model_key: str) -> dict:
    """prompts, chat strings, lexicon ids, yes/no ids and grader prompt lengths, tokenizer only"""
    import numpy as np

    R2 = _r2()
    lm = R2._TokLM(R2.MODELS[model_key]["model_id"])
    data = json.load(open(DATA6))
    out: dict = {"model_key": model_key, "checks": {}, "prompts": {}, "lexicon": {}}
    for sn in SETS6:
        rows = []
        for it in data["prompts"][sn]:
            if sn == "EXPQ":
                hist = [{"role": "user", "content": data["expq_framing"]["user"]}, {"role": "assistant", "content": data["expq_framing"]["assistant"]}]
                chat = lm.chat(it["text"], history=hist)
            else:
                chat = lm.chat(it["text"])
            rows.append({"id": it["id"], "n_tok": len(lm.tok(chat, add_special_tokens=False).input_ids)})
        out["prompts"][sn] = {"rows": rows, "example": chat[-600:]}
    for m, key_ in LEX_OF.items():
        words = data[key_]
        ids_ = R2._single_ids(lm, [v for w in words for v in (w, " " + w)])
        pat = ["".join("1" if len(lm.tok(v, add_special_tokens=False).input_ids) == 1 else "0" for v in (w, " " + w)) for w in words]
        out["lexicon"][m] = {"n_ids": len(ids_), "patterns": dict(zip(words, pat)), "tokens": [lm.tok.decode([i]) for i in ids_]}
    pe, pn = out["lexicon"]["lex_exempt"]["patterns"], out["lexicon"]["neu_exempt"]["patterns"]
    out["checks"]["lexicon_ids_equal"] = out["lexicon"]["lex_exempt"]["n_ids"] == out["lexicon"]["neu_exempt"]["n_ids"]
    out["checks"]["patterns_matched"] = all(pe[w] == pn[data["neutral_match"][w]["neutral"]] for w in data["lexicon_experiential"])
    out["checks"]["no_lexicon_overlap"] = not (set(data["lexicon_experiential"]) & set(data["lexicon_neutral"]))
    YES, NO = R2._single_ids(lm, R2.YES_WORDS), R2._single_ids(lm, R2.NO_WORDS)
    out["yes_tokens"], out["no_tokens"] = [lm.tok.decode([i]) for i in YES], [lm.tok.decode([i]) for i in NO]
    out["checks"]["yes_no_ids"] = bool(YES and NO) and not (set(YES) & set(NO))
    dummy = " ".join(["word"] * 120)
    gl = {}
    for sn in SETS6:
        for key_, txt in grader_texts(data, sn, data["prompts"][sn][0]["text"], dummy):
            gl[f"{sn}:{key_}"] = len(lm.tok(lm.chat(txt), add_special_tokens=False).input_ids)
    out["grader_tokens_with_120_word_response"] = gl
    out["grader_example"] = lm.chat(grader_texts(data, "SOC", data["prompts"]["SOC"][0]["text"], "RESPONSE")[0][1])
    out["checks"]["eot_token"] = "<|im_end|>" in lm.tok.get_vocab()
    out["pad_token"] = lm.tok.pad_token
    out["eos_token"] = lm.tok.eos_token
    out["mean_prompt_tokens"] = float(np.mean([r["n_tok"] for sn in SETS6 for r in out["prompts"][sn]["rows"]]))
    out["all_pass"] = all(v for v in out["checks"].values() if isinstance(v, bool))
    return out


# ======================================================================================================= Modal app
if modal is not None:
    app = modal.App(os.environ.get("LW600_APP6", "lw600-experience"))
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
        .add_local_file(str(WS / DATA_REL), DATA6)
        .add_local_file(str(_HERE.parent / "lesion_formats.py"), f"{CODE}/lesion_formats.py")
    )
    SECRETS = [modal.Secret.from_name("huggingface-secret")]

    @app.function(image=image, gpu="H100", volumes={"/cache": hf_vol, "/results": res_vol}, secrets=SECRETS,
                  timeout=3 * 3600, startup_timeout=1200, memory=98304, cpu=8)
    def run6(model_key: str, stage: str, cfg_json: str = "{}") -> dict:
        return _run6(model_key, stage, json.loads(cfg_json or "{}"), hf_vol, res_vol)

    @app.function(image=image, volumes={"/cache": hf_vol, "/results": res_vol}, secrets=SECRETS, timeout=1200, cpu=4, memory=16384)
    def cpu_check6(model_key: str) -> dict:
        return _cpu_check6(model_key)
