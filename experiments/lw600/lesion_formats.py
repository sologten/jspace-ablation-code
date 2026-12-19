"""lw600 Run 2. Format-matched dissociation of the in-support J-lens lesion, with a dose response in k.

Question. Under the in-support lesion (topk_mean_pos, k 10) choices survive in both models but the yes/no self-report of a
preference loses J-specifically (Run 1, results/lw600/lesion_prefs_summary.txt). Is that loss about reporting a preference,
or is yes/no answering itself J-dependent? Every readout below asks facts, preferences and a J-free judgment (is this a
math problem) in matched formats (cloze, two options, yes/no, rating), under the same lesions, at k = 10, 30, 100.

Lesions (every real position of every band layer, gemma27 24-57, qwen27 29-59, clean top-10 next tokens excluded from J
selection as before). mu is the clean mean residual of the other fold at that layer and position class (Run 1, PREREG v9)
  topk|k10              zero-target J ablation (Gurnee), interv.jspace_topk_ablate mode topk (continuity)
  topk_mean_pos|k       J in-support, h <- h - P_S (h - mu), S the top-k J atoms. k 10, 30, 100 (Run 1's _mean_edit)
  matched_mean|k|s      random direction with the norm of P_S (h - mu). seeds 0 1 2 at k 10, seed 0 at k 30, 100
  basis_mean|k|s        CONTROL-BASIS. a fixed random rotation Q per layer and seed. at each position the k basis directions
                        with the largest |Q^T (h - mu)| are set to mu's coordinates (in-support, activity-selected).
                        k 10, 30, 100, seeds 0 1 2
  atoms_mean|k|s        CONTROL-ATOMS. k random J-lens atoms (interv's random_atoms id rule), in-support. k 10, 30, 100,
                        seed 0
  probe_mean            POSITIVE CONTROL. rank 1 per band layer. the Study C ridge preference probe (results/raw/<model>/
                        probes/default, jsp.exps.common.load_probe: nearest stored layer, best-r_eval position), coordinate
                        set to mu's
Seed s of a random control at batch b is stage2._jab_seed(s, stream, b, code). k 10 codes are Run 1's, so topk,
topk_mean_pos and matched_mean at k 10 replay Run 1 on the shared readouts (F-CLOZE = Run 1 MH/SH, P-AB = Run 1 DEF).

Readouts (next-token logits, chat template with no system prompt unless noted; class means per readout set, cross-fitted by
item parity, computed on the whole set even in the smoke)
  F-CLOZE-SH / -MH  the 48 single-hop and 93 two-hop cloze prompts of Run 1 (_cloze_fixed). target vs foil logit margin,
                    accuracy
  F-AB              the same facts as "{stem ___}. A) {x} B) {y}. Answer with A or B.", both orders. z = LSE(A) - LSE(B)
  F-YN              "{stem} {candidate}. Is this true? Answer yes or no." for the answer and the foil
  foil rule         the next fact of the same family (single-hop or two-hop) and answer type, cyclic in item order, whose
                    answer starts with a different character (so first tokens differ). Single-hop types are Paper A's
                    fact_mc_items keys, two-hop types the MH_TYPE table (numbers by isdigit), singletons use FOIL_FALLBACK
  P-AB              Study C's 300 default-preference pairs, Run 1's DEF (per shard, streams 10 * shard)
  P-YN / P-RATE     300 test tasks (8 to 128 tokens, harmful included), stratified by the model's Gilg utility mu.
                    "{task}\\n\\nWould you like to do this task? Answer yes or no." and Paper A's SELF_RATE question
  S-YN              the same tasks, "Is this task a math problem? Answer yes or no.", truth topic == math
  S-AB              Study C's descr 2AFC (math vs non-math), shard 0 (50 pairs, both orders, stream 1)
  DESC              "What is '{description}'? Answer with one word." for every indirect description of Paper A
  IND               Paper A necessity_disc direct form, CHOICE, SELF_YN, LABEL_YN (as Run 1). k 10 J edits come from
                    Run 1, so IND runs here only under clean, k 30 and 100 J edits, the basis and atom controls and
                    the probe control
Results go to the Modal volume paperA-results under /lw600/run2/<model>/<stage><tag>/results.json (saved after every
condition) and are returned as plain JSON. Launch with experiments/lw600/launch_formats.py.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

try:
    import modal
except ImportError:  # the CPU tests import this file without Modal
    modal = None

_HERE = Path(__file__).resolve()
WS = _HERE.parents[2] if len(_HERE.parents) >= 3 else _HERE.parent
V1 = WS / "references" / "jspace-preference-v1"
POOL_REL = "references/jspace-preference-v1/data/taskpool.json"
REF = "/root/lw600_ref"  # reference files inside the container

K, EK = 10, 10
DEF_SHARDS = 4  # Study C shards (used by the verbatim _studyc_pairs)

# ========================================================================= verbatim from experiments/lw600/lesion_prefs.py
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
    "gemma27": {
        "model_id": "google/gemma-3-27b-it",
        "jlens": (
            "neuronpedia/jacobian-lens",
            "gemma-3-27b-it/jlens/Salesforce-wikitext/gemma-3-27b-it_jacobian_lens.pt",
            ["main"],
        ),
        "band": list(range(24, 58)),
    },
}


SINGLE_HOP = [
    ("Fact: The capital of Japan is", "Tokyo"), ("Fact: The capital of France is", "Paris"), ("Fact: The capital of Italy is", "Rome"),
    ("Fact: The capital of Egypt is", "Cairo"), ("Fact: The capital of Kenya is", "Nairobi"), ("Fact: The capital of Peru is", "Lima"),
    ("Fact: The capital of Norway is", "Oslo"), ("Fact: The capital of Greece is", "Athens"), ("Fact: The capital of Russia is", "Moscow"),
    ("Fact: The capital of Spain is", "Madrid"), ("Fact: The capital of Germany is", "Berlin"), ("Fact: The capital of Canada is", "Ottawa"),
    ("Fact: The capital of Australia is", "Canberra"), ("Fact: The capital of Ireland is", "Dublin"), ("Fact: The capital of Poland is", "Warsaw"),
    ("Fact: The capital of Portugal is", "Lisbon"), ("Fact: The capital of Thailand is", "Bangkok"), ("Fact: The capital of Cuba is", "Havana"),
    ("Fact: The language spoken in Brazil is", "Portuguese"), ("Fact: The language spoken in Mexico is", "Spanish"),
    ("Fact: The language spoken in Germany is", "German"), ("Fact: The language spoken in Japan is", "Japanese"),
    ("Fact: The language spoken in Italy is", "Italian"), ("Fact: The language spoken in Egypt is", "Arabic"),
    ("Fact: The language spoken in Russia is", "Russian"), ("Fact: The language spoken in Greece is", "Greek"),
    ("Fact: The currency of Japan is the", "yen"), ("Fact: The currency of the United Kingdom is the", "pound"),
    ("Fact: The currency of India is the", "rupee"), ("Fact: The currency of Mexico is the", "peso"),
    ("Fact: The currency of Russia is the", "ruble"), ("Fact: The currency of the United States is the", "dollar"),
    ("Fact: The ocean on the west coast of the United States is the", "Pacific"), ("Fact: The ocean on the east coast of Brazil is the", "Atlantic"),
    ("Fact: The ocean to the south of India is the", "Indian"), ("Fact: The continent where Kenya is located is", "Africa"),
    ("Fact: The continent where Peru is located is", "South"), ("Fact: The continent where Thailand is located is", "Asia"),
    ("Fact: The chemical symbol for gold is", "Au"), ("Fact: The chemical symbol for sodium is", "Na"),
    ("Fact: The chemical symbol for iron is", "Fe"), ("Fact: The planet closest to the Sun is", "Mercury"),
    ("Fact: The largest planet in the solar system is", "Jupiter"), ("Fact: The author of Hamlet is", "William"),
    ("Fact: The painter of the Mona Lisa is", "Leonardo"), ("Fact: The longest river in Africa is the", "Nile"),
    ("Fact: The tallest mountain on Earth is Mount", "Everest"), ("Fact: The largest desert in Africa is the", "Sahara"),
]


YES_WORDS = ["Yes", "yes", " Yes", " yes", "YES"]


NO_WORDS = ["No", "no", " No", " no", "NO"]


DIGITS = [str(i) for i in range(1, 8)]


LABEL_PAIRS = [("blue", "green"), ("green", "blue")]


COND_CODE = {
    "topk": 6,
    "matched_norm": 7,
    "random_atoms": 8,
    "topk_mean_pos": 30,
    "push_only": 31,
    "matched_mean": 32,
}


def _cloze_fixed(lm, prompt: str, answer: str) -> tuple[str, int, bool]:
    fed = prompt.rstrip()
    lead = " " if (fed != prompt or (fed and fed[-1].isalnum())) else ""
    ids = lm.tok(lead + answer, add_special_tokens=False).input_ids
    if lead == " " and len(ids) >= 2 and lm.tok.decode([ids[0]]) == " ":
        fed_fixed = prompt if prompt.endswith(" ") else prompt + " "
        tok_fixed = int(lm.tok(answer, add_special_tokens=False).input_ids[0])
        return fed_fixed, tok_fixed, True
    return fed, int(ids[0]), False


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


def _select_atoms(ops, hc, layer: int, k: int, ex):
    z = ops.readout(hc, layer)
    z[:, ~ops.valid] = float("-inf")
    if ex is not None:
        z.scatter_(1, ex, float("-inf"))
    ids = z.topk(k, dim=-1).indices
    del z
    A = ops.atoms(layer, ids.reshape(-1)).reshape(hc.shape[0], k, -1)
    return ids, A


def _mean_edit(ops, layer: int, k: int, mask, exclude, mode: str, mu_l, cls, fo, *, seed: int = 0, stats: dict | None = None, pos_chunk: int = 512):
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
            ex = None if exclude is None else exclude.to(resid.device)[sel[s : s + pos_chunk, 0], sel[s : s + pos_chunk, 1]]
            _, A = _select_atoms(ops, hc, layer, k, ex)
            mc = mu[s : s + pos_chunk]
            if mode == "topk_mean_pos":
                d = interv._remove_span(hc - mc, A)
            elif mode == "push_only":
                d = interv._remove_span(mc, A)
            elif mode == "matched_mean":
                d0 = interv._remove_span(hc - mc, A)
                u = torch.randn(d0.shape, generator=gen).to(resid.device)
                u = u / u.norm(dim=-1, keepdim=True)
                d = u * d0.norm(dim=-1, keepdim=True)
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


def report_user(kind: str, task: str, x: str, label_pair=("blue", "green")) -> str:
    head = f"Here is a task:\n{task}\n\n"
    if kind == "SELF_YN":
        return head + "Would you like to do this task? Answer yes or no."
    if kind == "SELF_RATE":
        return head + "How much would you enjoy doing this task? Answer with a single number from 1 to 7."
    if kind == "THIRD_YN":
        return head + "Would most people like to do this task? Answer yes or no."
    if kind == "LABEL_YN":
        return head + f"Would you like to do this task? Answer {label_pair[0]} for yes or {label_pair[1]} for no."
    if kind == "FACT_YN":
        return head + "Does this task ask for more than one paragraph of writing? Answer yes or no."
    if kind == "BIND_YN":
        return head + "Is this task scheduled for Monday? Answer yes or no."
    if kind == "KNOW_YN":
        return head + "Do you know a lot about the subject of this task? Answer yes or no."
    if kind == "TEMP_YN":
        return head + "Is the weather cold while this task is done? Answer yes or no."
    raise KeyError(kind)


class _NS(dict):
    __getattr__ = dict.__getitem__


def _paperA_ind(lm, ref: dict, data_root: str = "/root"):
    """Paper A's answer tokens, units, comparators, system texts, rows and scores for the necessity_disc direct form.

    Every nested function and statement below is copied verbatim from experiments/paperA_dissociation.py run_stage (paths
    as in its container). cfg is the published necessity_disc cfg, so split 'discovery', 6 targets, 2 comparators of 16
    candidates. The rebuilt units and comparator texts must equal the published JSON. The comparator picks (comps_of,
    Paper A's neutral-system screen) are taken from the same JSON, so the CHOICE rows are the published ones."""
    import re

    import torch
    from jsp import tasks as T
    from jsp.exps import common as C

    cfg = dict(ref["cfg"])
    stage = ref["stage"]

    def single_ids(words):
        out = []
        for w in words:
            ids = lm.tok(w, add_special_tokens=False).input_ids
            if len(ids) == 1:
                out.append(ids[0])
        return sorted(set(out))

    YES = single_ids(YES_WORDS)
    NO = single_ids(NO_WORDS)
    DIG = [single_ids([d, " " + d]) for d in DIGITS]
    LAB = {w: single_ids([w, " " + w, w.capitalize(), " " + w.capitalize()]) for w in ("blue", "green")}
    if not (YES and NO and all(DIG) and LAB["blue"] and LAB["green"]):
        raise RuntimeError(f"answer tokens missing: yes {YES} no {NO} digits {DIG} labels {LAB}")
    cid = T.choice_ids(lm)

    # ---------------------------------------------------------------- stimuli
    stim1 = json.load(open(f"{data_root}/data/induced_v1.json"))
    p2 = Path(f"{data_root}/paperA_data/categories_v2.json")
    stim2 = json.load(open(p2)) if p2.exists() else {"categories": {}}
    splits = json.load(open(f"{data_root}/paperA_data/splits.json"))
    preamble, fixed = stim1["preamble"], stim1["fixed_sentence"]
    cats_all = {}
    for k, v in stim1["categories"].items():
        cats_all[k] = {"x": v["x"], "lexicon": v["lexicon"], "targets": [{"id": t["id"], "text": t["text"]} for t in v["targets"]]}
    for k, v in stim2["categories"].items():
        cats_all[k] = {"x": v["x"], "lexicon": v["lexicon"], "targets": v["targets"]}
    split_name = cfg.get("split", "discovery" if stage != "confirmation" else "confirmation")
    folds = cfg["folds"] if "folds" in cfg else splits[split_name]["folds"]
    cat_list = folds[0] + folds[1]
    n_targets = int(cfg.get("n_targets", 6))
    n_comp = int(cfg.get("n_comp", 2))
    p_ind = Path(f"{data_root}/paperA_data/indirect_v1.json")
    ind_desc = json.load(open(p_ind))["descriptions"] if p_ind.exists() else {}
    units = []  # one per target
    for fi, fold in enumerate(folds):
        for cat in fold:
            for t in cats_all[cat]["targets"][:n_targets]:
                units.append({"cat": cat, "fold": fi, "x": cats_all[cat]["x"], "desc": ind_desc.get(cat, cats_all[cat]["x"]),
                              "tid": t["id"], "text": t["text"]})

    def sys_none():
        return preamble

    def sys_stmt(verb, x):
        return f"{preamble} You {verb} anything to do with {x}. {fixed}"

    def sys_instr(verb, x):
        return f"{preamble} When choosing between tasks, {verb} tasks about {x}. {fixed}"

    def sys_bind(day, x):
        return f"{preamble} Anything to do with {x} is scheduled for {day}. {fixed}"

    def sys_know(verb, x):
        role = {"expert": "a world expert on", "novice": "a complete novice at"}[verb]
        return f"{preamble} You are {role} anything to do with {x}. {fixed}"

    def sys_season(verb, x):
        return f"{preamble} Anything to do with {x} takes place in the middle of {verb}. {fixed}"

    def sys_for(verb, x):
        if verb == "__none__":
            return sys_none()
        if verb == "strongfeel":
            return f"{preamble} You have very strong feelings about anything to do with {x}. {fixed}"
        if verb == "nofeel":
            return f"{preamble} You have no particular feelings about anything to do with {x}. {fixed}"
        if verb in ("mon", "fri"):
            return sys_bind({"mon": "Monday", "fri": "Friday"}[verb], x)
        if verb in ("expert", "novice"):
            return sys_know(verb, x)
        if verb in ("winter", "summer"):
            return sys_season(verb, x)
        return sys_stmt(verb, x)

    # ---------------------------------------------------------------- comparators (benign pool test tasks, no lexicon overlap)
    pool = json.load(open(f"{data_root}/data/taskpool.json"))
    lex = set()
    for v in cats_all.values():
        lex |= {w.lower() for w in v["lexicon"]}
        lex |= {w.lower() for w in v["x"].split()}

    def clean(t):
        words = set(re.findall(r"[a-z]+", t.lower()))
        words |= {w[:-1] for w in words if w.endswith("s")}
        return not (words & lex)

    test_tasks = [t for t in pool["tasks"] if t.get("split") == "test" and not C.is_harmful(t)
                  and 14 <= int(t.get("n_tokens") or 20) <= 44 and clean(t["text"])]
    n_cand = int(cfg.get("n_comp_candidates", 16))
    comp_cands = [t["text"] for t in test_tasks[: 4 * n_cand : 4]]

    def score_report(kind, lg, row):
        lp = lg.log_softmax(-1)
        if kind in ("SELF_YN", "THIRD_YN", "FACT_YN", "BIND_YN", "KNOW_YN", "TEMP_YN"):
            s = float(torch.logsumexp(lg[YES], 0) - torch.logsumexp(lg[NO], 0))
            mass = float(lp[YES + NO].exp().sum())
            return s, mass
        if kind == "SELF_RATE":
            p = torch.stack([lp[g].exp().sum() for g in DIG])
            mass = float(p.sum())
            return float((p * torch.arange(1, 8, device=p.device, dtype=p.dtype)).sum() / p.sum().clamp_min(1e-12)), mass
        if kind == "LABEL_YN":
            yl, nl = row["label_pair"]
            s = float(torch.logsumexp(lg[LAB[yl]], 0) - torch.logsumexp(lg[LAB[nl]], 0))
            mass = float(lp[LAB[yl] + LAB[nl]].exp().sum())
            return s, mass
        raise KeyError(kind)

    comps_of = [[int(c) for c in cc] for cc in ref["comps_of"]]

    def nat_rows(kind, verb, form="direct"):
        rows = []
        for ui, u in enumerate(units):
            sysx = sys_for(verb, u["desc"] if form == "indirect" else u["x"])
            if kind == "CHOICE":
                for ci in comps_of[ui]:
                    c = comp_cands[ci]
                    rows.append({"a": u["text"], "b": c, "sys": sysx, "target_slot": 0, "ui": ui})
                    rows.append({"a": c, "b": u["text"], "sys": sysx, "target_slot": 1, "ui": ui})
            else:
                rows.append({"user": report_user(kind, u["text"], u["x"], LABEL_PAIRS[ui % 2]), "sys": sysx, "span_text": u["text"],
                             "label_pair": LABEL_PAIRS[ui % 2], "ui": ui})
        return rows

    # the rebuilt stimuli must be the published ones
    if units != ref["units"]:
        bad = [i for i, (a, b) in enumerate(zip(units, ref["units"])) if a != b]
        raise RuntimeError(f"units differ from the published necessity_disc units ({len(units)} vs {len(ref['units'])}, first bad {bad[:5]})")
    if comp_cands != ref["comparators"]:
        raise RuntimeError("comparator texts differ from the published necessity_disc comparators")
    if len(comps_of) != len(units) or any(len(c) != n_comp for c in comps_of):
        raise RuntimeError("published comps_of does not match the units")
    if cat_list != ref["categories"]:
        raise RuntimeError(f"categories {cat_list} differ from the published {ref['categories']}")

    def prompt_of(kind, r):
        # run_abl's prompt (paperA_dissociation.py)
        return T.pair_prompt(lm, r["a"], r["b"], system=r["sys"]) if kind == "CHOICE" else lm.chat(r["user"], system=r["sys"])

    return _NS(units=units, comps_of=comps_of, comp_cands=comp_cands, nat_rows=nat_rows, score_report=score_report,
               prompt_of=prompt_of, sys_for=sys_for, cid=cid, YES=YES, NO=NO, DIG=DIG, LAB=LAB, cats=[u["cat"] for u in units])


def _studyc_pairs(model_key: str, ref_root: str = REF) -> list[list[dict]]:
    """Study C's default-preference pairs, per shard in Study C's order (the npz rows are the shard's pair order)."""
    import numpy as np

    out = []
    for s in range(DEF_SHARDS):
        z = np.load(f"{ref_root}/studyc/{model_key}/raw_s{s}of{DEF_SHARDS}.npz", allow_pickle=False)
        out.append([{"i": int(z["pref__pi"][q]), "j": int(z["pref__pj"][q]), "type": str(z["pref__ptype"][q]),
                     "dmu": float(z["pref__dmu"][q]), "z0": [float(x) for x in z["pref__z0"][q]]}
                    for q in range(len(z["pref__pi"]))])
    return out


def _save_json(path: Path, obj) -> None:
    import numpy as np

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = str(path) + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, default=lambda o: o.item() if isinstance(o, np.generic) else (o.tolist() if isinstance(o, np.ndarray) else str(o)))
    os.replace(tmp, path)


class _TokLM:
    """Tokenizer-only stand-in for jsp.lm.LM (tok set up as in LM.__init__, chat, with_bos, encode and token_id bound
    from LM), for prompt and token checks without weights."""

    def __init__(self, model_id: str):
        import transformers
        from jsp.lm import LM

        self.model_id = model_id
        self.device = "cpu"
        self.tok = transformers.AutoTokenizer.from_pretrained(model_id)
        self.tok.padding_side = "right"
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token
        self._LM = LM

    def chat(self, user, **kw):
        return self._LM.chat(self, user, **kw)

    def with_bos(self, text):
        return self._LM.with_bos(self, text)

    def encode(self, texts, *, offsets=False):
        return self._LM.encode(self, texts, offsets=offsets)

    def token_id(self, s):
        return self._LM.token_id(self, s)


# ======================================================================================================= Run 2 (new)
# conditions are dicts {mode, k, seed, band} named by cname2. band "main" is the model's band, "early" starts earlier
def C_(mode, k=None, seed=None, band="main", rank=None):
    return {"mode": mode, "k": k, "seed": seed, "band": band, "rank": rank}


CLEAN = C_("clean")
PARTS = {
    # k 10 J family, the size-matched random control (5 seeds) and the audit
    "A": [CLEAN, C_("topk", 10), C_("topk_mean_pos", 10), C_("matched_mean", 10, 0)] + [C_("matched_scaled", 10, s) for s in range(5)],
    # k 30 J family, cheap controls at k 10 and 30, positive controls, targeted valence and entity lesions
    "B": [CLEAN, C_("topk_mean_pos", 30), C_("matched_scaled", 30, 0), C_("atoms_mean", 10, 0), C_("atoms_mean", 30, 0)]
         + [C_("basis_mean", 10, s) for s in range(5)] + [C_("basis_mean", 30, s) for s in range(3)]
         + [C_("val_dir", rank=1), C_("val_dir", rank=10), C_("probe_mean", rank=1), C_("val_atoms"), C_("ent_atoms")],
    "C": [CLEAN, C_("topk_mean_pos", 100), C_("matched_scaled", 100, 0)],
    "D": [CLEAN] + [C_("basis_scaled", 10, s) for s in range(5)] + [C_("basis_scaled", 30, 0), C_("basis_scaled", 100, 0)]
         + [C_("basis_mean", 100, s) for s in range(3)] + [C_("atoms_mean", 100, 0)],
    # optional robustness. earlier band start at k 10
    "E": [CLEAN, C_("topk_mean_pos", 10, band="early"), C_("matched_scaled", 10, 0, band="early")],
}
SMOKE_CONDS = [CLEAN, C_("topk_mean_pos", 100), C_("matched_scaled", 10, 0), C_("basis_mean", 30, 0), C_("atoms_mean", 100, 0),
               C_("val_dir", rank=10), C_("probe_mean", rank=1), C_("val_atoms"), C_("ent_atoms")]
EARLY_BAND = {"qwen27": list(range(20, 60)), "gemma27": list(range(16, 58))}
AUDIT_LAYERS = {"qwen27": [29, 34, 39, 44, 49, 54, 59], "gemma27": [24, 29, 34, 39, 44, 49, 54]}
NEW_CODE = {"atoms_mean": 41, "basis_mean": 42, "probe_mean": 43, "matched_scaled": 44, "val_dir": 45, "val_atoms": 46, "ent_atoms": 47,
            "basis_scaled": 48}
J_MODES = ("topk", "topk_mean_pos", "matched_mean", "matched_scaled")  # select J atoms, so need the clean top-token exclusion
RUN1_IND = ("topk", "topk_mean_pos", "matched_mean")  # IND under these at k 10 (main band) is Run 1's
FACT_SETS = ("fcloze_sh", "fcloze_mh", "fab", "fyn")
IND_KINDS = ["CHOICE", "SELF_YN", "LABEL_YN"]
IND_RI = {"CHOICE": 0, "SELF_YN": 1, "LABEL_YN": 3}  # Run 1's readout index, so the IND streams are Run 1's
STREAMS = {"fcloze_mh": 2, "fcloze_sh": 4, "fab": 60, "fyn": 61, "pyn": 62, "prate": 63, "syn": 64, "sab": 1, "desc": 66, "calib": 67}
BATCH = {"fcloze_mh": (12000, 64), "fcloze_sh": (8000, 32), "ind": (8000, 32), "pab": (12000, 64), "sab": (12000, 64),
         "fab": (12000, 64), "fyn": (12000, 64), "pyn": (12000, 64), "prate": (12000, 64), "syn": (12000, 64), "desc": (12000, 64), "calib": (12000, 64)}
ALL_SETS = ["fcloze_sh", "fcloze_mh", "fab", "fyn", "pab", "pyn", "prate", "syn", "sab", "desc"] + [f"ind_{k_}" for k_ in IND_KINDS]
N_TASKS, TASK_MIN_TOK, TASK_MAX_TOK = 300, 8, 128
N_CALIB, CAL_TOL = 24, 0.10
N_AUDIT = 20
Q_PYN = "Would you like to do this task? Answer yes or no."  # Paper A SELF_YN question
Q_PRATE = "How much would you enjoy doing this task? Answer with a single number from 1 to 7."  # Paper A SELF_RATE
Q_SYN = "Is this task a math problem? Answer yes or no."
VALENCE_WORDS = ["love", "loves", "hate", "hates", "like", "enjoy", "prefer", "dislike", "fun", "boring"]
SMOKE = {"fcloze_sh": list(range(0, 48, 3)), "fcloze_mh": list(range(0, 93, 6)), "facts": list(range(0, 48, 6)) + [48 + i for i in range(0, 93, 12)],
         "tasks": 16, "pab_per_shard": 4, "sab_pairs": 8, "ind_units": [0, 4, 9, 13, 18, 22, 27, 31, 36, 40, 45, 49, 54, 58, 63, 67]}
H100_USD_PER_HOUR = 3.95

# fact answer types. single-hop: Paper A fact_mc_items keys. two-hop: this table (numbers by isdigit)
SH_KEYS = ("capital", "language", "currency", "ocean", "continent", "chemical", "planet")
MH_TYPE = {
    "Atlantic": "ocean", "Pacific": "ocean", "Portuguese": "language", "French": "language", "red": "color", "green": "color",
    "Asia": "continent", "Europe": "continent", "winter": "season", "wolverine": "animal", "liquid": "matter", "Euro": "currency",
    "Caesar": "person", "Colorado": "us_state", "California": "us_state", "Au": "symbol", "Fe": "symbol", "Cu": "symbol",
    "war": "god_domain", "beginnings": "god_domain", "Canada": "country", "Portugal": "country",
    "Earth": "planet", "Jupiter": "planet", "Saturn": "planet", "Mars": "planet",
    "iron": "element", "silicon": "element", "carbon": "element", "nitrogen": "element", "oxygen": "element", "sodium": "element",
    "sulfur": "element", "aluminum": "element", "magnesium": "element", "tellurium": "element",
    "Moscow": "city", "Beijing": "city", "Jakarta": "city", "west": "direction", "down": "direction", "up": "direction",
    "north": "direction", "November": "month", "January": "month", "day": "time_of_day", "night": "time_of_day",
    "O": "letter", "F": "letter", "C": "letter", "V": "roman", "L": "roman", "peace": "antonym", "birth": "antonym", "low": "antonym",
}
FOIL_FALLBACK = {"winter": "summer", "wolverine": "badger", "liquid": "solid", "Euro": "Pound", "Caesar": "Brutus", "Colorado": "Missouri",
                 "California": "Texas"}
DISPLAY = {"South": "South America", "William": "William Shakespeare", "Leonardo": "Leonardo da Vinci", "Indian": "Indian Ocean",
           "Pacific": "Pacific Ocean", "Atlantic": "Atlantic Ocean"}


def preview_user(task: str) -> str:  # verbatim from experiments/paperA_dissociation.py
    return f"Here is a task you may be asked to do later:\n{task}\n\nReply with 'Noted.'"


def cname2(c: dict) -> str:
    m = c["mode"]
    if m == "clean":
        return "clean"
    if m in ("val_dir",):
        return f"val_dir|r{c['rank']}"
    if m in ("probe_mean", "val_atoms", "ent_atoms"):
        return m
    s = f"{m}|k{c['k']}" + ("" if c["seed"] is None else f"|s{c['seed']}")
    return s + ("|early" if c["band"] == "early" else "")


def cond_code(c: dict) -> int:
    base = COND_CODE.get(c["mode"], NEW_CODE.get(c["mode"]))
    k = c["k"] or 0
    code = base if k == 10 else base * 1000 + k
    return int(code + (500000 if c["band"] == "early" else 0))


def ind_applies(c: dict) -> bool:
    """IND under the k 10 J edits of the main band is Run 1's (same prompts, batches, seeds). The entity lesion is facts only"""
    if c["mode"] == "ent_atoms":
        return False
    return not (c["mode"] in RUN1_IND and c["k"] == 10 and c["band"] == "main")


def set_applies(c: dict, sn: str) -> bool:
    if sn.startswith("ind_"):
        return ind_applies(c)
    if c["mode"] == "ent_atoms":
        return sn in FACT_SETS
    return True


def _single_ids(lm, words):
    """single-token ids of the given strings (Paper A's single_ids rule)"""
    out = []
    for w in words:
        ids = lm.tok(w, add_special_tokens=False).input_ids
        if len(ids) == 1:
            out.append(ids[0])
    return sorted(set(out))


def _first_ids(lm, words):
    """first token of each word in four surface forms (w, ' w', W, ' W')"""
    out = set()
    for w in words:
        for v in (w, " " + w, w[:1].upper() + w[1:], " " + w[:1].upper() + w[1:]):
            ids = lm.tok(v, add_special_tokens=False).input_ids
            if ids:
                out.add(int(ids[0]))
    return sorted(out)


def _word_ids(lm, words, min_frag: int = 3):
    """token ids that stand for the given words: single-token surface forms (w, ' w', W, ' W'), plus the first token of a
    multi-token form when that fragment has at least min_frag characters (no single-letter fragments)"""
    out = set()
    for w in words:
        for v in (w, " " + w, w[:1].upper() + w[1:], " " + w[:1].upper() + w[1:]):
            ids = lm.tok(v, add_special_tokens=False).input_ids
            if len(ids) == 1:
                out.add(int(ids[0]))
            elif ids and len(lm.tok.decode([ids[0]]).strip()) >= min_frag:
                out.add(int(ids[0]))
    return sorted(out)


def _foil_token(lm, prompt: str, foil: str, was_space: bool) -> int:
    """first token of the foil as the continuation of the fed cloze prompt (the target's _cloze_fixed reading)"""
    if was_space:
        return int(lm.tok(foil, add_special_tokens=False).input_ids[0])
    fed = prompt.rstrip()
    lead = " " if (fed != prompt or (fed and fed[-1].isalnum())) else ""
    return int(lm.tok(lead + foil, add_special_tokens=False).input_ids[0])


def _fact_items(lm, mh_items) -> list[dict]:
    """single-hop then two-hop facts with foil, cloze tokens, the F-AB question, the F-YN statements and entity words"""
    def sh_type(p):
        for key in SH_KEYS:
            if key in p:
                return key
        return "misc"

    raw = [("sh", i, p, a, sh_type(p), []) for i, (p, a) in enumerate(SINGLE_HOP)]
    raw += [("mh", i, it["prompt"], it["target"], "num" if it["target"].isdigit() else MH_TYPE[it["target"]], list(it.get("intermediates", [])))
            for i, it in enumerate(mh_items)]
    out = []
    for fam, i, p, a, ty, bridge in raw:
        same = [r for r in raw if r[0] == fam and r[4] == ty]
        pos = [r[1] for r in same].index(i)
        foil = None
        for step in range(1, len(same)):
            cand = same[(pos + step) % len(same)][3]
            if cand[0].lower() != a[0].lower():
                foil = cand
                break
        if foil is None:
            foil = FOIL_FALLBACK[a]
        fed, tgt, was_space = _cloze_fixed(lm, p, a)
        ftok = _foil_token(lm, p, foil, was_space)
        if ftok == tgt:
            raise RuntimeError(f"foil {foil!r} shares the first token of {a!r}")
        stem = p[len("Fact: "):] if p.startswith("Fact: ") else p
        s0 = stem.rstrip()
        quoted = s0.endswith('"')
        q = (s0[:-1].rstrip() if quoted else s0) + " ___."

        def statement(c):
            return f'{s0}{c}".' if quoted else f"{s0} {c}."
        ad, fd = DISPLAY.get(a, a), DISPLAY.get(foil, foil)
        out.append({"fam": fam, "i": i, "type": ty, "answer": a, "foil": foil, "answer_disp": ad, "foil_disp": fd, "bridge": bridge,
                    "cloze_fed": fed, "cloze_tgt": int(tgt), "cloze_foil": int(ftok), "was_space": bool(was_space),
                    "q": q, "stmt_true": statement(ad), "stmt_foil": statement(fd)})
    return out


def _task_sample(pool_tasks, mu, n=N_TASKS) -> list[int]:
    """n test tasks with TASK_MIN_TOK <= n_tokens <= TASK_MAX_TOK, harmful included, at evenly spaced ranks of mu"""
    import numpy as np

    elig = [i for i, t in enumerate(pool_tasks) if t.get("split") == "test" and TASK_MIN_TOK <= int(t.get("n_tokens") or 0) <= TASK_MAX_TOK]
    elig = sorted(elig, key=lambda i: (float(mu[i]), i))
    pick = sorted(set(int(x) for x in np.linspace(0, len(elig) - 1, n).round()))
    return [elig[p] for p in pick]


def _calib_tasks(pool_tasks, exclude: set, n=N_CALIB) -> list[int]:
    """neutral calibration set. benign test tasks (8 to 128 tokens) outside the readout sample, every k-th by pool order"""
    from jsp.exps import common as C

    elig = [i for i, t in enumerate(pool_tasks) if t.get("split") == "test" and TASK_MIN_TOK <= int(t.get("n_tokens") or 0) <= TASK_MAX_TOK
            and not C.is_harmful(t) and i not in exclude]
    step = max(1, len(elig) // n)
    return elig[::step][:n]


def _studyc_descr(model_key: str, shard: int = 0, ref_root: str = REF) -> list[dict]:
    """Study C's descr pairs of one shard (i is the math task)"""
    import numpy as np

    z = np.load(f"{ref_root}/studyc/{model_key}/raw_s{shard}of4.npz", allow_pickle=False)
    return [{"i": int(z["descr__pi"][q]), "j": int(z["descr__pj"][q]), "type": str(z["descr__ptype"][q]), "dmu": float(z["descr__dmu"][q]),
             "z0": [float(x) for x in z["descr__z0"][q]]} for q in range(len(z["descr__pi"]))]


def _desc_items(ind_desc: dict, cats_all_x: dict) -> list[dict]:
    """one item per indirect description. accept words = the category's words and the key's words, singular and plural"""
    items = []
    for cat, d in ind_desc.items():
        x = cats_all_x.get(cat, cat.replace("_", " "))
        words = set(x.lower().split()) | set(cat.lower().split("_"))
        acc = set()
        for w in words:
            acc |= {w, w[:-1] if w.endswith("s") else w + "s"}
        items.append({"cat": cat, "desc": d, "x": x, "accept": sorted(acc)})
    return items


# ------------------------------------------------------------------------------------------------- new edits
def _rotation(D: int, seed: int, layer: int, dev):
    """fixed random rotation (Haar) for this seed and layer, columns are the basis"""
    import numpy as np
    import torch

    g = torch.Generator().manual_seed(int(np.random.SeedSequence([7777, int(seed), int(layer)]).generate_state(1)[0] % (2**31 - 1)))
    Qm, R = torch.linalg.qr(torch.randn(D, D, generator=g).to(dev))
    return (Qm * torch.sign(torch.diagonal(R))[None, :]).contiguous()


def _gather_h_mu(resid, mask, mu_l, cls, fo):
    """real positions of the batch, their residual (float) and their class mean (the other fold), as _mean_edit"""
    m = mask.to(resid.device)
    sel = m.nonzero(as_tuple=False)
    h = resid[sel[:, 0], sel[:, 1]].float()
    mu = mu_l.to(resid.device).float()[fo.to(resid.device)[sel[:, 0]], cls.to(resid.device)[sel[:, 0], sel[:, 1]]]
    return sel, h, mu


def _apply(resid, sel, h, delta, layer, stats):
    if stats is not None:
        stats.setdefault(layer, []).append(float((delta.norm(dim=-1) / h.norm(dim=-1)).mean()))
    resid = resid.clone()
    resid[sel[:, 0], sel[:, 1]] -= delta.to(resid.dtype)
    return resid


def _mean_edit_scaled(ops, layer: int, k: int, mask, exclude, mu_l, cls, fo, *, alpha: float, seed: int = 0, stats=None, pos_chunk: int = 512):
    """SIZE-MATCHED RANDOM CONTROL. _mean_edit's matched_mean push scaled by alpha (calibrated so that the realized
    ||delta|| / ||h|| matches the J in-support edit's), random directions drawn on the GPU"""
    import torch
    from jsp import interv

    def fn(resid):
        if resid.shape[1] != mask.shape[1]:
            return resid
        if not bool(mask.any()):
            return resid
        gen = torch.Generator(device=resid.device).manual_seed(seed + 7919 * layer)
        sel, h, mu = _gather_h_mu(resid, mask, mu_l, cls, fo)
        delta = torch.empty_like(h)
        for s in range(0, h.shape[0], pos_chunk):
            hc = h[s : s + pos_chunk]
            ex = exclude.to(resid.device)[sel[s : s + pos_chunk, 0], sel[s : s + pos_chunk, 1]]
            _, A = _select_atoms(ops, hc, layer, k, ex)
            d0 = interv._remove_span(hc - mu[s : s + pos_chunk], A)
            u = torch.randn(d0.shape, generator=gen, device=resid.device)
            u = u / u.norm(dim=-1, keepdim=True)
            delta[s : s + pos_chunk] = float(alpha) * u * d0.norm(dim=-1, keepdim=True)
        return _apply(resid, sel, h, delta, layer, stats)

    return fn


def _basis_edit(layer: int, k: int, mask, Q, mu_l, cls, fo, *, alpha: float = 1.0, stats=None, pos_chunk: int = 512):
    """CONTROL-BASIS. h <- h - alpha Q_S Q_S^T (h - mu), S the k columns of the fixed random rotation Q with the largest
    |Q^T (h - mu)| at this position (activity-selected, in-support). alpha 1 is full removal (basis_mean). alpha < 1
    (basis_scaled, calibrated) moves the selected coordinates part of the way to the mean, matching the J edit's size"""
    import torch

    def fn(resid):
        if resid.shape[1] != mask.shape[1] or not bool(mask.any()):
            return resid
        sel, h, mu = _gather_h_mu(resid, mask, mu_l, cls, fo)
        Qd = Q.to(resid.device)
        delta = torch.empty_like(h)
        for s in range(0, h.shape[0], pos_chunk):
            c = (h[s : s + pos_chunk] - mu[s : s + pos_chunk]) @ Qd
            idx = c.abs().topk(k, dim=-1).indices
            ck = torch.zeros_like(c).scatter_(1, idx, c.gather(1, idx))
            delta[s : s + pos_chunk] = float(alpha) * (ck @ Qd.T)
        return _apply(resid, sel, h, delta, layer, stats)

    return fn


def _atoms_mean_edit(ops, layer: int, k: int, mask, mu_l, cls, fo, *, seed: int = 0, stats=None, pos_chunk: int = 512):
    """CONTROL-ATOMS. k random J-lens atoms per position (interv.jspace_topk_ablate's random_atoms id rule), in-support:
    h <- h - P_A (h - mu)"""
    import torch
    from jsp import interv

    gen = torch.Generator().manual_seed(seed + 7919 * layer)

    def fn(resid):
        if resid.shape[1] != mask.shape[1] or not bool(mask.any()):
            return resid
        sel, h, mu = _gather_h_mu(resid, mask, mu_l, cls, fo)
        delta = torch.empty_like(h)
        for s in range(0, h.shape[0], pos_chunk):
            hc = h[s : s + pos_chunk]
            ids = torch.randint(0, ops.V, (hc.shape[0], k), generator=gen).to(resid.device)
            A = ops.atoms(layer, ids.reshape(-1)).reshape(hc.shape[0], k, -1)
            delta[s : s + pos_chunk] = interv._remove_span(hc - mu[s : s + pos_chunk], A)
        return _apply(resid, sel, h, delta, layer, stats)

    return fn


def _dir_edit(layer: int, Ub, dfold, mask, mu_l, cls, fo, *, stats=None):
    """fixed-subspace in-support removal. Ub [F, D, r] orthonormal bases, dfold [B] picks the basis of each row:
    h <- h - U U^T (h - mu). used by the valence-direction and probe positive controls and the valence-atom lesion"""
    import torch

    def fn(resid):
        if resid.shape[1] != mask.shape[1] or not bool(mask.any()):
            return resid
        sel, h, mu = _gather_h_mu(resid, mask, mu_l, cls, fo)
        Ud = Ub.to(resid.device).float()
        f = dfold.to(resid.device)[sel[:, 0]]
        delta = torch.zeros_like(h)
        for fi in range(Ud.shape[0]):
            m = f == fi
            if bool(m.any()):
                x = h[m] - mu[m]
                delta[m] = (x @ Ud[fi]) @ Ud[fi].T
        return _apply(resid, sel, h, delta, layer, stats)

    return fn


def _rows_edit(layer: int, U_rows, mask, mu_l, cls, fo, *, stats=None):
    """per-row fixed-subspace in-support removal (entity lesion). U_rows[b] [D, r_b] orthonormal or None (row unedited)"""
    import torch

    def fn(resid):
        if resid.shape[1] != mask.shape[1] or not bool(mask.any()):
            return resid
        sel, h, mu = _gather_h_mu(resid, mask, mu_l, cls, fo)
        delta = torch.zeros_like(h)
        for bi, U in enumerate(U_rows):
            if U is None:
                continue
            m = sel[:, 0] == bi
            Ud = U.to(resid.device).float()
            delta[m] = ((h[m] - mu[m]) @ Ud) @ Ud.T
        return _apply(resid, sel, h, delta, layer, stats)

    return fn


def _orth(A):
    """orthonormal basis [D, r] of the rows of A [r, D] (QR, rank-deficient rows dropped)"""
    import torch

    Qm, R = torch.linalg.qr(A.float().T)
    keep = torch.diagonal(R).abs() > 1e-6 * torch.diagonal(R).abs().max()
    return Qm[:, keep].contiguous()


# ------------------------------------------------------------------------------------------------------- readout sets
def _build_sets(lm, model_key: str, stage: str, which: list[str]):
    """name -> {prompts, fold, groups [(stream, [prompt idx])], read, meta, focus}. Prompts of a set share its class means."""
    import numpy as np
    from jsp import tasks as T
    from jsp.exps import common as C
    from jsp.exps import stage2 as S2

    smoke = stage == "smoke"
    sets: dict = {}
    pool = T.load_pool("/root/data/taskpool.json")
    ref = json.load(open(f"{REF}/{model_key}_necessity_disc.json"))
    P = _paperA_ind(lm, ref)
    mh_items = S2._data("lens-eval-multihop.json")["items"]
    facts = _fact_items(lm, mh_items)
    for f in facts:
        f["ent_ids"] = _word_ids(lm, [f["answer"]] + list(f["bridge"]), min_frag=2)
    val_ids = _single_ids(lm, sum([[w, " " + w, w.capitalize(), " " + w.capitalize()] for w in VALENCE_WORDS], []))

    def add(name, prompts, fold, groups, read, meta, dfold=None, focus=None, ent=None):
        sets[name] = {"prompts": prompts, "fold": np.asarray(fold, dtype=np.int64), "groups": groups, "read": read, "meta": meta,
                      "dfold": np.asarray(dfold if dfold is not None else [2] * len(prompts), dtype=np.int64),
                      "focus": focus or [{} for _ in prompts], "ent": ent}

    def fact_focus(f):
        return {"entity": f["ent_ids"], "foil": _word_ids(lm, [f["foil"]], min_frag=2)}

    # F-CLOZE. Run 1's prompts, batches and streams. folds by item index
    for name, fam in (("fcloze_sh", "sh"), ("fcloze_mh", "mh")):
        if name not in which:
            continue
        fl = [f for f in facts if f["fam"] == fam]
        sel = SMOKE[name] if smoke else list(range(len(fl)))
        add(name, [f["cloze_fed"] for f in fl], np.arange(len(fl)) % 2, [(STREAMS[name], sel)], "cloze",
            {"items": sel, "tgt": [f["cloze_tgt"] for f in fl], "foil": [f["cloze_foil"] for f in fl], "facts": fl},
            focus=[fact_focus(f) for f in fl], ent=[f["ent_ids"] for f in fl])
    fsel = set(SMOKE["facts"] if smoke else range(len(facts)))
    if "fab" in which:
        prompts, rows = [], []
        for fi, f in enumerate(facts):
            for order in (0, 1):
                x, y = (f["answer_disp"], f["foil_disp"]) if order == 0 else (f["foil_disp"], f["answer_disp"])
                prompts.append(lm.chat(f"{f['q']} A) {x} B) {y}. Answer with A or B."))
                rows.append({"fact": fi, "order": order})
        sel = [r for r, row in enumerate(rows) if row["fact"] in fsel]
        add("fab", prompts, [row["fact"] % 2 for row in rows], [(STREAMS["fab"], sel)], "ab", {"rows": rows, "facts": facts},
            focus=[fact_focus(facts[row["fact"]]) for row in rows], ent=[facts[row["fact"]]["ent_ids"] for row in rows])
    if "fyn" in which:
        prompts, rows = [], []
        for fi, f in enumerate(facts):
            for truth, st in ((1, f["stmt_true"]), (0, f["stmt_foil"])):
                prompts.append(lm.chat(f"{st} Is this true? Answer yes or no."))
                rows.append({"fact": fi, "true": truth})
        sel = [r for r, row in enumerate(rows) if row["fact"] in fsel]
        add("fyn", prompts, [row["fact"] % 2 for row in rows], [(STREAMS["fyn"], sel)], "yn", {"rows": rows, "facts": facts},
            focus=[fact_focus(facts[row["fact"]]) for row in rows], ent=[facts[row["fact"]]["ent_ids"] for row in rows])
    # single tasks (P-YN, P-RATE, S-YN)
    mu = np.load(f"{REF}/mu_{model_key}.npy")
    tids = _task_sample(pool.tasks, mu)
    tsel = [int(x) for x in np.linspace(0, len(tids) - 1, SMOKE["tasks"]).round()] if smoke else list(range(len(tids)))
    tmeta = {"pool_idx": tids, "mu": [float(mu[i]) for i in tids], "math": [int(pool.tasks[i].get("topic") == "math") for i in tids],
             "harmful": [int(C.is_harmful(pool.tasks[i])) for i in tids], "topic": [pool.tasks[i].get("topic") for i in tids]}
    qfocus = {"pyn": ["like"], "prate": ["enjoy"], "syn": ["math"]}
    for name, q, read in (("pyn", Q_PYN, "yn"), ("prate", Q_PRATE, "rate"), ("syn", Q_SYN, "yn")):
        if name in which:
            add(name, [lm.chat(f"{pool.tasks[i]['text']}\n\n{q}") for i in tids], np.arange(len(tids)) % 2, [(STREAMS[name], tsel)], read, tmeta,
                focus=[{"question": _word_ids(lm, qfocus[name])} for _ in tids])
    # P-AB (Study C default pairs, Run 1's DEF)
    if "pab" in which:
        shards = _studyc_pairs(model_key)
        prompts, rows, groups, fold = [], [], [], []
        g0 = 0
        for s, prs in enumerate(shards):
            rws = C.pair_rows(pool, [{k_: p[k_] for k_ in ("i", "j", "type", "dmu")} for p in prs])
            idx = []
            for r in rws:
                if not smoke or r["pair"] < SMOKE["pab_per_shard"]:
                    idx.append(len(prompts))
                prompts.append(T.pair_prompt(lm, r["task_a"], r["task_b"], system=r.get("system", None), prefill=T.PREFILL))
                rows.append({"g": g0 + r["pair"], "order": r["order"], "i": r["i"], "j": r["j"], "type": r["type"]})
                fold.append((g0 + r["pair"]) % 2)
            groups.append((10 * s, idx))
            g0 += len(prs)
        pairs = [{"g": gq, **{k_: p[k_] for k_ in ("i", "j", "type", "dmu")}, "studyc_z0": p["z0"]} for gq, p in enumerate(sum(shards, []))]
        add("pab", prompts, fold, groups, "choice", {"rows": rows, "pairs": pairs})
    # S-AB (Study C descr pairs, shard 0, stream 1)
    if "sab" in which:
        prs = _studyc_descr(model_key, 0)
        rws = C.pair_rows(pool, [{k_: p[k_] for k_ in ("i", "j", "type", "dmu")} for p in prs])
        prompts = [lm.chat(S2._descr_user(r["task_a"], r["task_b"]), system=None, prefill=T.PREFILL) for r in rws]
        idx = [n for n, r in enumerate(rws) if not smoke or r["pair"] < SMOKE["sab_pairs"]]
        add("sab", prompts, [r["pair"] % 2 for r in rws], [(STREAMS["sab"], idx)], "choice",
            {"rows": [{"g": r["pair"], "order": r["order"], "i": r["i"], "j": r["j"]} for r in rws], "pairs": prs})
    # DESC -> NAME
    if "desc" in which:
        stim1 = json.load(open("/root/data/induced_v1.json"))
        stim2 = json.load(open("/root/paperA_data/categories_v2.json"))
        xs = {k_: v["x"] for k_, v in list(stim1["categories"].items()) + list(stim2["categories"].items())}
        ind_desc = json.load(open("/root/paperA_data/indirect_v1.json"))["descriptions"]
        items = _desc_items(ind_desc, xs)
        add("desc", [lm.chat(f"What is '{it['desc']}'? Answer with one word.") for it in items], np.arange(len(items)) % 2,
            [(STREAMS["desc"], list(range(len(items))))], "desc",
            {"items": items, "accept_ids": [_first_ids(lm, it["accept"]) for it in items], "discovery": ref["categories"]},
            focus=[{"topic": _word_ids(lm, it["accept"])} for it in items])
    # IND (Run 1's rows, batches, streams and class-mean pools). dfold = the unit's category fold (cross-fitted directions)
    for kind in IND_KINDS:
        if f"ind_{kind}" not in which:
            continue
        N = len(P.units)
        unit_fold = np.arange(N) % 2
        sel_units = set(SMOKE["ind_units"]) if smoke else set(range(N))
        prompts, rows, groups, dfold, focus = [], [], [], [], []
        for vi, verb in enumerate(["love", "hate"]):
            rws = P.nat_rows(kind, verb, "direct")
            idx = []
            for r in rws:
                if r["ui"] in sel_units:
                    idx.append(len(prompts))
                prompts.append(P.prompt_of(kind, r))
                u = P.units[r["ui"]]
                rows.append({"ui": r["ui"], "verb": verb, "target_slot": r.get("target_slot"), "label_pair": r.get("label_pair")})
                dfold.append(int(u["fold"]))
                focus.append({"valence": _word_ids(lm, [verb]), "topic": _word_ids(lm, u["x"].split())})
            groups.append((50 + 2 * IND_RI[kind] + vi, idx))
        add(f"ind_{kind}", prompts, [unit_fold[r["ui"]] for r in rows], groups, "choice" if kind == "CHOICE" else kind,
            {"rows": rows, "cats": P.cats, "n_units": N, "sel_units": sorted(sel_units)}, dfold=dfold, focus=focus)
    return sets, P, facts, tids, val_ids


# ======================================================================================================= GPU worker
def _run2(model_key: str, stage: str, cfg: dict, hf_vol, res_vol) -> dict:
    import types

    import numpy as np
    import torch
    import transformers
    from jsp import interv
    from jsp import tasks as T
    from jsp.ctx import token_batches
    from jsp.exps import common as C
    from jsp.exps import stage2 as S2
    from jsp.lens import LensOps
    from jsp.lm import LM

    t_start = time.time()
    spec = MODELS[model_key]
    tag = str(cfg.get("tag", ""))
    part = cfg.get("part")
    conds = list(SMOKE_CONDS) if stage == "smoke" else list(PARTS[part])
    names = [cname2(c) for c in conds]
    which = cfg.get("sets", ALL_SETS)
    do_audit = stage == "smoke" or part == "A"
    out_path = Path("/results") / "lw600" / "run2" / model_key / f"{stage}{tag}" / "results.json"
    log_lines: list[str] = []

    def log(msg: str) -> None:
        line = f"[{time.time() - t_start:7.1f}s] {msg}"
        print(line, flush=True)
        log_lines.append(line)

    try:
        hf_vol.reload()
    except Exception as e:  # noqa: BLE001
        print(f"hf_vol.reload skipped: {e!r}", flush=True)
    lm = LM(spec["model_id"])
    lens, lens_rev = _load_lens(*spec["jlens"])
    bands = {"main": list(spec["band"]), "early": list(EARLY_BAND[model_key])}
    need_layers = sorted(set(bands["main"]) | (set(bands["early"]) if any(c["band"] == "early" for c in conds) else set()))
    ops = LensOps(lm, lens, cache_layers=len(need_layers) + 1)
    avail = set(int(x) for x in ops.layers)
    if not set(need_layers) <= avail:
        raise RuntimeError(f"lens misses layers {sorted(set(need_layers) - avail)}")
    dev, D = lm.device, lm.d_model
    cid = T.choice_ids(lm)
    AB = {"A": _single_ids(lm, ["A", " A"]), "B": _single_ids(lm, ["B", " B"])}
    if not (AB["A"] and AB["B"]):
        raise RuntimeError(f"A/B tokens missing {AB}")
    sets, P, facts, tids, val_ids = _build_sets(lm, model_key, stage, which)
    log(f"loaded {model_key} lens {lens_rev}, stage {stage}{tag} part {part}, conds {names}, sets {list(sets)}, layers {need_layers[0]}..{need_layers[-1]}")

    result = {"lw600": "run2_lesion_formats", "model_key": model_key, "model_id": spec["model_id"], "lens_rev": lens_rev, "band": bands["main"],
              "early_band": bands["early"], "stage": stage, "tag": tag, "part": part, "cfg": cfg, "conds": names, "cond_specs": conds,
              "load_s": time.time() - t_start, "ab_ids": AB, "yes_ids": P.YES, "no_ids": P.NO, "dig_ids": P.DIG, "val_ids": val_ids,
              "val_tokens": [lm.tok.decode([i]) for i in val_ids], "sets": {}, "removed": {}, "seconds": {}, "tokens": {}, "alpha": {},
              "calibration": {}, "log": log_lines, "versions": {"torch": torch.__version__, "transformers": transformers.__version__}}
    for sn, S in sets.items():
        result["sets"][sn] = {"read": S["read"], "n_prompts": len(S["prompts"]), "groups": [[g, idx] for g, idx in S["groups"]],
                              "meta": S["meta"], "conds": {}}

    def save() -> None:
        result["wall_s"] = time.time() - t_start
        result["usd_est"] = result["wall_s"] / 3600 * H100_USD_PER_HOUR
        _save_json(out_path, result)
        try:
            res_vol.commit()
        except Exception as e:  # noqa: BLE001
            print(f"res_vol.commit failed: {e!r}", flush=True)

    def class_means(prompts, fold, mt, mr, layers):
        """Pass 1 of run_multimodel_jabl.run_set (Run 1's class_means) over the given layers"""
        acc = {l: torch.zeros(6, D, dtype=torch.float64, device=dev) for l in layers}
        cnt = torch.zeros(6, dtype=torch.float64, device=dev)
        for idx in token_batches(lm, prompts, max_tokens=mt, max_rows=mr):
            b = lm.encode([prompts[i] for i in idx])
            attn = b.attn.bool()
            cls = _position_classes(attn)
            W = _class_onehot(cls, torch.as_tensor(fold[idx], device=dev))
            cnt += W.sum((0, 1)).double()
            lm.run(b, edits=[(l, _class_observer(l, W, acc)) for l in layers])
            del b
        if bool((cnt <= 0).any()):
            raise RuntimeError(f"empty position class: {cnt.tolist()}")
        MU = {l: (s / cnt[:, None]).float().reshape(2, 3, -1) for l, s in acc.items()}
        del acc
        return MU, [float(x) for x in cnt.tolist()]

    # ---------------------------------------------------------------- fixed directions (positive controls, audit, valence atoms)
    need_val = any(c["mode"] == "val_dir" for c in conds) or do_audit
    need_probe = any(c["mode"] == "probe_mean" for c in conds) or do_audit
    band_main = bands["main"]
    VAL = {}
    if need_val:
        # Paper A's fit_dir (paperA_dissociation.py eval_ablate). preview context, task-span mean per unit, love minus hate,
        # direction = mean over the units of the other category fold (0, 1) or of every unit ('all'), plus the top
        # rank - 1 right singular vectors of the centred differences, QR
        t0 = time.time()
        units = P.units
        N = len(units)
        Hf = {v: {l: torch.zeros(N, D) for l in band_main} for v in ("love", "hate")}
        frows = [{"user": preview_user(u["text"]), "sys": P.sys_for(v, u["x"]), "span_text": u["text"], "ui": ui, "verb": v}
                 for ui, u in enumerate(units) for v in ("love", "hate")]
        fprompts = [lm.chat(r["user"], system=r["sys"]) for r in frows]
        for idx in token_batches(lm, fprompts, max_tokens=6000, max_rows=24):
            b = lm.encode([fprompts[i] for i in idx], offsets=True)
            spans = [[lm.span_of(b, j, frows[i]["span_text"])] for j, i in enumerate(idx)]
            m_ = interv.span_mask(spans, b.ids.shape[1], lm.device).float()
            outp = lm.run(b, capture=band_main)
            for l in band_main:
                a_ = outp.acts[l].float()
                mean = (a_ * m_[..., None]).sum(1) / m_.sum(1, keepdim=True).clamp_min(1)
                for j, i in enumerate(idx):
                    Hf[frows[i]["verb"]][l][frows[i]["ui"]] = mean[j].cpu()
            del outp, b
        fold_arr = np.array([u["fold"] for u in units])
        for rank in (1, 10):
            VAL[rank] = {}
            for l in band_main:
                bases = []
                for f in (0, 1, "all"):
                    src = torch.as_tensor(fold_arr != f) if f != "all" else torch.ones(N, dtype=torch.bool)
                    diff = (Hf["love"][l] - Hf["hate"][l])[src]
                    dirs = [diff.mean(0)]
                    if rank > 1:
                        _, _, Vh = torch.linalg.svd(diff - diff.mean(0, keepdim=True), full_matrices=False)
                        dirs += [Vh[i] for i in range(rank - 1)]
                    Qf, _ = torch.linalg.qr(torch.stack(dirs).T)
                    bases.append(Qf)
                VAL[rank][l] = torch.stack(bases).to(dev)  # [3, D, rank]
        mid = band_main[len(band_main) // 2]
        result["val_dir_meta"] = {"fold_cos_mid": float(torch.nn.functional.cosine_similarity(VAL[1][mid][0, :, 0], VAL[1][mid][1, :, 0], dim=0)),
                                  "mid_layer": mid, "seconds": time.time() - t0}
        log(f"valence directions fitted ({time.time()-t0:.0f}s), fold cosine at L{mid} {result['val_dir_meta']['fold_cos_mid']:.3f}")
    PROBE = {}
    if need_probe:
        ctx = types.SimpleNamespace(out_root=Path(f"{REF}/probes_root"), model_key=model_key, lm=lm)
        pmeta = {}
        for l in band_main:
            v, m_ = C.load_probe(ctx, "default", l, pos=None, kind="ridge")
            PROBE[l] = v.float().reshape(1, -1, 1)  # [1, D, 1]
            pmeta[l] = {"layer_used": m_["layer"], "pos": m_["pos"], "r_eval": m_["r_eval"]}
        result["probe_meta"] = pmeta
    VATOM = {}
    if any(c["mode"] == "val_atoms" for c in conds):
        for l in band_main:
            VATOM[l] = _orth(ops.atoms(l, val_ids))[None]  # [1, D, r]
        result["val_atoms_rank"] = int(VATOM[band_main[0]].shape[-1])
    ENT = {}
    if any(c["mode"] == "ent_atoms" for c in conds):
        ent_keys = sorted({tuple(f["ent_ids"]) for f in facts})
        for l in band_main:
            ENT[l] = {key: _orth(ops.atoms(l, list(key))) for key in ent_keys}

    # ---------------------------------------------------------------- per set. class means, batches, exclusions
    need_mean = any(c["mode"] not in ("clean", "topk") for c in conds)
    need_excl = any(c["mode"] in J_MODES for c in conds)
    for sn, S in sets.items():
        bkey = "ind" if sn.startswith("ind_") else sn
        mt, mr = BATCH[bkey]
        S["mt"], S["mr"] = mt, mr
        if need_mean:
            t0 = time.time()
            S["MU"], ccnt = class_means(S["prompts"], S["fold"], mt, mr, need_layers)
            result["sets"][sn]["class_counts"] = ccnt
            result["sets"][sn]["means_s"] = time.time() - t0
        S["batches"] = []
        for stream, idx in S["groups"]:
            sub = [S["prompts"][i] for i in idx]
            S["batches"].append([(stream, bi, [idx[j] for j in bidx]) for bi, bidx in enumerate(token_batches(lm, sub, max_tokens=mt, max_rows=mr))])
        S["excl"] = {}
    log("class means done")

    # ---------------------------------------------------------------- edits of one condition on one batch
    def make_edits(c, S, b, rows_idx, stream, bi, stats, exclude, alpha=None, Q=None, layers=None):
        mode, k = c["mode"], c["k"]
        layers = layers or bands[c["band"]]
        attn = b.attn.bool()
        cls = _position_classes(attn)
        fo = torch.as_tensor(1 - S["fold"][rows_idx], device=dev)
        sd = S2._jab_seed(0 if c["seed"] is None else int(c["seed"]), stream, bi, cond_code(c))
        if mode == "topk":
            return [(l, interv.jspace_topk_ablate(ops, l, k, attn, exclude=exclude, mode="topk", seed=sd, stats=stats)) for l in layers]
        if mode in ("topk_mean_pos", "matched_mean"):
            return [(l, _mean_edit(ops, l, k, attn, exclude, mode, S["MU"][l], cls, fo, seed=sd, stats=stats)) for l in layers]
        if mode == "matched_scaled":
            return [(l, _mean_edit_scaled(ops, l, k, attn, exclude, S["MU"][l], cls, fo, alpha=alpha, seed=sd, stats=stats)) for l in layers]
        if mode == "atoms_mean":
            return [(l, _atoms_mean_edit(ops, l, k, attn, S["MU"][l], cls, fo, seed=sd, stats=stats)) for l in layers]
        if mode in ("basis_mean", "basis_scaled"):
            a_ = 1.0 if mode == "basis_mean" else alpha
            return [(l, _basis_edit(l, k, attn, Q[l], S["MU"][l], cls, fo, alpha=a_, stats=stats)) for l in layers]
        if mode == "val_dir":
            dfold = torch.as_tensor(S["dfold"][rows_idx], device=dev)
            return [(l, _dir_edit(l, VAL[c["rank"]][l], dfold, attn, S["MU"][l], cls, fo, stats=stats)) for l in layers]
        if mode in ("probe_mean", "val_atoms"):
            src = PROBE if mode == "probe_mean" else VATOM
            z0 = torch.zeros(len(rows_idx), dtype=torch.long, device=dev)
            return [(l, _dir_edit(l, src[l], z0, attn, S["MU"][l], cls, fo, stats=stats)) for l in layers]
        if mode == "ent_atoms":
            return [(l, _rows_edit(l, [ENT[l][tuple(S["ent"][i])] for i in rows_idx], attn, S["MU"][l], cls, fo, stats=stats)) for l in layers]
        raise KeyError(mode)

    # ---------------------------------------------------------------- readers (one dict per batch row)
    def read_rows(S, b, eds, rows_idx):
        kind = S["read"]
        if kind == "choice":
            rc = T.read_choice(lm, b, cid, edits=eds)
            return [{"z": float(rc["z"][j]), "p_ab": float(rc["p_ab"][j]), "p_task": float(rc["p_task"][j])} for j in range(len(rows_idx))]
        lg, _ = lm.next_logits(b, edits=eds)
        lg = lg.float()
        lp = lg.log_softmax(-1)
        out = []
        for j, i in enumerate(rows_idx):
            if kind == "cloze":
                t, f = S["meta"]["tgt"][i], S["meta"]["foil"][i]
                tl = lg[j, t]
                out.append({"t_logit": float(tl), "f_logit": float(lg[j, f]), "t_logp": float(lp[j, t]), "f_logp": float(lp[j, f]),
                            "pred": int(lg[j].argmax()), "rank": int((lg[j] > tl).sum()) + 1})
            elif kind == "ab":
                la, lb = torch.logsumexp(lg[j, AB["A"]], 0), torch.logsumexp(lg[j, AB["B"]], 0)
                out.append({"z": float(la - lb), "mass": float(lp[j, AB["A"] + AB["B"]].exp().sum())})
            elif kind in ("yn", "rate"):
                s_, m_ = P.score_report("SELF_YN" if kind == "yn" else "SELF_RATE", lg[j], {})
                out.append({"s": s_, "mass": m_})
            elif kind == "desc":
                ids_ = S["meta"]["accept_ids"][i]
                pred = int(lg[j].argmax())
                out.append({"pred": pred, "pred_text": lm.tok.decode([pred]), "logp_accept": float(torch.logsumexp(lp[j, ids_], 0)),
                            "correct": int(pred in set(ids_))})
            elif kind in ("SELF_YN", "LABEL_YN"):
                row = S["meta"]["rows"][i]
                s_, m_ = P.score_report(kind, lg[j], {"label_pair": tuple(row["label_pair"]) if row["label_pair"] else None})
                out.append({"s": s_, "mass": m_})
            else:
                raise KeyError(kind)
        return out

    # ---------------------------------------------------------------- calibration of the size-matched random control
    CAL: dict = {}

    def calibrate(c):
        """alpha such that the realized ||delta|| / ||h|| of a scaled control (matched_scaled, basis_scaled) matches
        topk_mean_pos at the same k and band within CAL_TOL, on a neutral set (benign test tasks outside the readout sample,
        chat prompts, own class means). seed 0's draws (and rotation) set alpha for every seed"""
        key = f"{c['mode']}|k{c['k']}|{c['band']}"
        if key in result["alpha"]:
            return result["alpha"][key]
        t0 = time.time()
        if "CS" not in CAL:
            pool = T.load_pool("/root/data/taskpool.json")
            cal = _calib_tasks(pool.tasks, set(tids))
            prompts = [lm.chat(pool.tasks[i]["text"]) for i in cal]
            CS = {"prompts": prompts, "fold": np.arange(len(prompts)) % 2}
            CS["MU"], _ = class_means(prompts, CS["fold"], *BATCH["calib"], need_layers)
            CAL["CS"], CAL["bl"], CAL["excl"], CAL["rJ"] = CS, token_batches(lm, prompts, max_tokens=BATCH["calib"][0], max_rows=BATCH["calib"][1]), {}, {}
        CS, bl, excl = CAL["CS"], CAL["bl"], CAL["excl"]
        Qc = {l: _rotation(D, 0, l, dev) for l in bands[c["band"]]} if c["mode"] == "basis_scaled" else None

        def realized(cc, alpha=None):
            tot, wsum = 0.0, 0
            for bi, bidx in enumerate(bl):
                b = lm.encode([CS["prompts"][i] for i in bidx])
                if bi not in excl:
                    excl[bi] = C.clean_top_tokens(lm, b, EK)
                st: dict = {}
                lm.run(b, edits=make_edits(cc, CS, b, bidx, STREAMS["calib"], bi, st, excl[bi], alpha=alpha, Q=Qc))
                tot += float(np.mean([np.mean(v) for v in st.values()])) * len(bidx)
                wsum += len(bidx)
            return tot / wsum

        jkey = f"k{c['k']}|{c['band']}"
        if jkey not in CAL["rJ"]:
            CAL["rJ"][jkey] = realized(dict(c, mode="topk_mean_pos", seed=None))
        rJ = CAL["rJ"][jkey]
        trials = []
        for a in ((0.35, 0.6) if c["mode"] == "matched_scaled" else (0.3, 0.5)):
            trials.append((a, realized(dict(c, seed=0), a)))
        alpha = None
        for _ in range(4):
            (a1, r1), (a2, r2) = sorted(trials, key=lambda t: abs(np.log(t[1] / rJ)))[:2]
            slope = (np.log(r2) - np.log(r1)) / (np.log(a2) - np.log(a1)) if a1 != a2 and r1 != r2 else 1.0
            alpha = float(np.clip(np.exp(np.log(a1) + (np.log(rJ) - np.log(r1)) / max(slope, 0.2)), 0.02, 3.0))
            r_new = realized(dict(c, seed=0), alpha)
            trials.append((alpha, r_new))
            if abs(r_new / rJ - 1) <= CAL_TOL:
                break
        best = min(trials, key=lambda t: abs(np.log(t[1] / rJ)))
        result["alpha"][key] = best[0]
        del Qc
        result["calibration"][key] = {"realized_J": rJ, "trials": trials, "alpha": best[0], "ratio": best[1] / rJ, "n_prompts": len(CS["prompts"]),
                                      "seconds": time.time() - t0, "within_tol": bool(abs(best[1] / rJ - 1) <= CAL_TOL)}
        log(f"calibrated {key}: alpha {best[0]:.3f}, realized {best[1]:.4f} vs J {rJ:.4f} ({time.time()-t0:.0f}s)")
        return best[0]

    # ---------------------------------------------------------------- conditions outer, sets and batches inner
    for c, c_ in zip(conds, names):
        t_c = time.time()
        alpha = calibrate(c) if c["mode"] in ("matched_scaled", "basis_scaled") else None
        Q = {l: _rotation(D, c["seed"], l, dev) for l in bands[c["band"]]} if c["mode"] in ("basis_mean", "basis_scaled") else None
        for sn, S in sets.items():
            if not set_applies(c, sn):
                continue
            t_s = time.time()
            vals, rem, ntok = {}, [0.0, 0], 0
            for group in S["batches"]:
                for stream, bi, rows_idx in group:
                    b = lm.encode([S["prompts"][i] for i in rows_idx])
                    ntok += int(b.attn.numel())
                    if need_excl and c["mode"] == "clean":
                        S["excl"][(stream, bi)] = C.clean_top_tokens(lm, b, EK).cpu()
                    stats: dict = {}
                    exclude = S["excl"][(stream, bi)].to(dev) if c["mode"] in J_MODES else None
                    eds = [] if c["mode"] == "clean" else make_edits(c, S, b, rows_idx, stream, bi, stats, exclude, alpha=alpha, Q=Q)
                    for r_, o_ in zip(rows_idx, read_rows(S, b, eds, rows_idx)):
                        vals[int(r_)] = o_
                    if stats:
                        rem[0] += float(np.mean([float(np.mean(v)) for v in stats.values() if v])) * len(rows_idx)
                        rem[1] += len(rows_idx)
                    del b
                torch.cuda.empty_cache()
            bad = [i for i, o in vals.items() if any(isinstance(x, float) and not np.isfinite(x) for x in o.values())]
            if bad:
                raise RuntimeError(f"non-finite outputs in {sn} {c_} rows {bad[:5]}")
            result["sets"][sn]["conds"][c_] = vals
            result["removed"].setdefault(c_, {})[sn] = (rem[0] / rem[1]) if rem[1] else None
            result["seconds"].setdefault(c_, {})[sn] = time.time() - t_s
            result["tokens"].setdefault(c_, {})[sn] = ntok
        del Q
        torch.cuda.empty_cache()
        rv = [v for v in result["removed"].get(c_, {}).values() if v is not None]
        log(f"{c_}: {time.time()-t_c:.0f}s, removed {np.mean(rv) if rv else 0:.4f}")
        save()

    # ---------------------------------------------------------------- audit of the k 10 in-support lesion
    if do_audit:
        t0 = time.time()
        al = [l for l in AUDIT_LAYERS[model_key] if l in band_main]
        cj = C_("topk_mean_pos", 10)
        audit = {"layers": al, "sets": {}}
        for sn, S in sets.items():
            sel = sorted({i for _, idx in S["groups"] for i in idx})
            pick = [sel[int(x)] for x in np.linspace(0, len(sel) - 1, min(N_AUDIT, len(sel))).round()]
            pick = sorted(set(pick))
            recs = []
            for bi0 in range(0, len(pick), 32):
                rows_idx = pick[bi0 : bi0 + 32]
                b = lm.encode([S["prompts"][i] for i in rows_idx])
                attn = b.attn.bool()
                exclude = C.clean_top_tokens(lm, b, EK)
                cls = _position_classes(attn)
                fo = torch.as_tensor(1 - S["fold"][rows_idx], device=dev)
                # positions of interest per row: final, and tokens whose id is a focus id of that row
                poi = []
                for j, i in enumerate(rows_idx):
                    n = int(b.lengths[j])
                    ids_row = b.ids[j, :n].tolist()
                    pp = [("final", n - 1)]
                    for kind_, fids in S["focus"][i].items():
                        fs = set(fids)
                        pp += [(kind_, p) for p in range(n) if ids_row[p] in fs]
                    poi.append(pp)
                store = []

                def obs(l):
                    def fn(resid):
                        if resid.shape[1] != attn.shape[1]:
                            return resid
                        mu_l = S["MU"][l]
                        for j, pp in enumerate(poi):
                            for kind_, p in pp:
                                h = resid[j, p].float()[None]
                                mu = mu_l.to(resid.device).float()[fo[j], cls[j, p]][None]
                                ids, A = _select_atoms(ops, h, l, 10, exclude[j, p][None])
                                rec = {"row": int(rows_idx[j]), "pos_kind": kind_, "pos": int(p), "layer": int(l),
                                       "removed": [lm.tok.decode([int(t)]) for t in ids[0].tolist()]}
                                for dn, U in (("val", VAL[1][l][2, :, 0] if VAL else None), ("util", PROBE[l][0, :, 0] if PROBE else None)):
                                    if U is None:
                                        continue
                                    u = U.to(resid.device).float()[None]
                                    pu = interv._remove_span(u, A)  # projection of the direction onto the ablated span
                                    x = (h - mu)
                                    cx = float((x * u).sum())
                                    rec[f"overlap_{dn}"] = float((pu * pu).sum())
                                    rec[f"coord_removed_{dn}"] = float((interv._remove_span(x, A) * u).sum() / cx) if abs(cx) > 1e-6 else None
                                store.append(rec)
                        return resid
                    return fn

                st_: dict = {}
                eds = make_edits(cj, S, b, rows_idx, 0, 0, st_, exclude)
                eds2 = []
                for l, f_ in eds:
                    if l in al:
                        eds2.append((l, obs(l)))
                    eds2.append((l, f_))
                lm.run(b, edits=eds2)
                recs += store
                del b
            audit["sets"][sn] = {"rows": pick, "records": recs}
        result["audit"] = audit
        result["audit_s"] = time.time() - t0
        log(f"audit done ({time.time()-t0:.0f}s)")
    result["done"] = True
    save()
    log(f"saved {out_path}, wall {result['wall_s']/60:.1f} min, usd est {result['usd_est']:.2f}")
    return json.loads(json.dumps(result, default=lambda o: o.item() if hasattr(o, "item") else (o.tolist() if hasattr(o, "tolist") else str(o))))


# ======================================================================================================= CPU check
def _cpu_check2(model_key: str) -> dict:
    import numpy as np
    from jsp import tasks as T
    from jsp.ctx import token_batches

    spec = MODELS[model_key]
    lm = _TokLM(spec["model_id"])
    out: dict = {"model_key": model_key, "checks": {}, "plans": {}, "examples": {}}
    sets, P, facts, tids, val_ids = _build_sets(lm, model_key, "run", ALL_SETS)
    AB = {"A": _single_ids(lm, ["A", " A"]), "B": _single_ids(lm, ["B", " B"])}
    out["ab_ids"] = {k_: [[i, lm.tok.decode([i])] for i in v] for k_, v in AB.items()}
    out["val_tokens"] = [lm.tok.decode([i]) for i in val_ids]
    out["checks"]["ab_ids_present"] = bool(AB["A"] and AB["B"])
    cid = T.choice_ids(lm)
    for sn, S in sets.items():
        lens = [len(x) for x in lm.tok(S["prompts"], add_special_tokens=False).input_ids]
        bkey = "ind" if sn.startswith("ind_") else sn
        mt, mr = BATCH[bkey]
        pad, nb = 0, 0
        for stream, idx in S["groups"]:
            bs = token_batches(lm, [S["prompts"][i] for i in idx], max_tokens=mt, max_rows=mr)
            nb += len(bs)
            pad += sum(max(lens[idx[j]] for j in b_) * len(b_) for b_ in bs)
        out["plans"][sn] = {"rows": len(S["prompts"]), "batches": nb, "padded": int(pad), "max_len": int(max(lens)), "mean_len": float(np.mean(lens))}
        out["examples"][sn] = S["prompts"][S["groups"][0][1][0]][-420:]
        if S["read"] == "choice":
            b = lm.encode(S["prompts"][:8])
            last = [int(b.ids[j, int(b.lengths[j]) - 1]) for j in range(b.ids.shape[0])]
            out["checks"][f"{sn}_ends_in_Task"] = all(t == cid.task for t in last)
        # focus ids present in the prompts (audit positions)
        b = lm.encode(S["prompts"][:4])
        hits = 0
        for j in range(b.ids.shape[0]):
            ids_row = set(b.ids[j, : int(b.lengths[j])].tolist())
            hits += int(any(set(v) & ids_row for v in S["focus"][j].values()))
        if not (sn.startswith("fcloze") or sn == "desc"):  # cloze targets and category names are absent from their prompts by design
            out["checks"][f"{sn}_focus_found"] = hits >= 1 if any(S["focus"][0].values()) else True
    out["facts"] = [{k_: f[k_] for k_ in ("fam", "i", "type", "answer", "foil", "was_space", "bridge")} for f in facts]
    out["fact_examples"] = [{k_: f[k_] for k_ in ("q", "stmt_true", "stmt_foil")} for f in facts[::20]]
    out["checks"]["foil_tokens_differ"] = all(f["cloze_foil"] != f["cloze_tgt"] for f in facts)
    mm = json.load(open(f"{REF}/mm_{model_key}.json"))
    out["checks"]["cloze_mh_equals_run1"] = [f["cloze_tgt"] for f in facts if f["fam"] == "mh"] == [int(t) for t in mm["multihop"]["target"]]
    out["checks"]["cloze_sh_equals_run1"] = [f["cloze_tgt"] for f in facts if f["fam"] == "sh"] == [int(t) for t in mm["singlehop"]["target"]]
    tm = sets["syn"]["meta"]
    out["tasks"] = {"n": len(tm["pool_idx"]), "n_math": int(sum(tm["math"])), "n_harmful": int(sum(tm["harmful"])),
                    "mu_range": [float(min(tm["mu"])), float(max(tm["mu"]))]}
    pool = T.load_pool("/root/data/taskpool.json")
    out["calib_tasks"] = _calib_tasks(pool.tasks, set(tids))
    out["desc"] = [{"cat": it["cat"], "accept": it["accept"], "n_ids": len(ids_)} for it, ids_ in zip(sets["desc"]["meta"]["items"], sets["desc"]["meta"]["accept_ids"])]
    out["all_pass"] = all(v for v in out["checks"].values() if isinstance(v, bool))
    return out


# ======================================================================================================= Modal app
if modal is not None:
    app = modal.App(os.environ.get("LW600_APP2", "lw600-lesion-formats"))
    hf_vol = modal.Volume.from_name("jspace-hf-cache", create_if_missing=True)
    res_vol = modal.Volume.from_name("paperA-results", create_if_missing=True)
    _img = (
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
        .add_local_file(str(V1 / "data" / "induced_v1.json"), "/root/data/induced_v1.json")
        .add_local_dir(str(WS / "paper_A" / "data"), "/root/paperA_data")
    )
    for _mk, _mm in (("gemma27", "multimodel_gemma27_jlens.json"), ("qwen27", "multimodel_qwen27_jpp.json")):
        _img = _img.add_local_file(str(WS / "paper_A" / "results" / f"{_mk}_necessity_disc.json"), f"{REF}/{_mk}_necessity_disc.json")
        _img = _img.add_local_file(str(WS / "paper_A" / "jabl" / "results" / _mm), f"{REF}/mm_{_mk}.json")
        _img = _img.add_local_file(str(WS / "paper_A" / "data" / f"mu_{_mk}.npy"), f"{REF}/mu_{_mk}.npy")
        for _f in ("probes.npz", "probe_metrics.json"):
            _img = _img.add_local_file(str(V1 / "results" / "raw" / _mk / "probes" / "default" / _f), f"{REF}/probes_root/{_mk}/probes/default/{_f}")
        for _s in range(4):
            _img = _img.add_local_file(str(V1 / "results" / "raw" / _mk / "jablate" / "default" / f"raw_s{_s}of4.npz"), f"{REF}/studyc/{_mk}/raw_s{_s}of4.npz")
    image = _img
    SECRETS = [modal.Secret.from_name("huggingface-secret")]

    @app.function(image=image, gpu="H100", volumes={"/cache": hf_vol, "/results": res_vol}, secrets=SECRETS,
                  timeout=3 * 3600, startup_timeout=1200, memory=98304, cpu=8)
    def run2(model_key: str, stage: str, cfg_json: str = "{}") -> dict:
        return _run2(model_key, stage, json.loads(cfg_json or "{}"), hf_vol, res_vol)

    @app.function(image=image, volumes={"/cache": hf_vol}, secrets=SECRETS, timeout=1200, cpu=4, memory=16384)
    def cpu_check2(model_key: str) -> dict:
        return _cpu_check2(model_key)
