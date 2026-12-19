"""Run 57: turn the orchestrator's item file into the harness's own file formats, and run the pre-registered tokenizer checks with both tokenizers
before any model call. Pre-registration: LW600_prereg_run57.md (binding). The item file is read and never changed. Refuses to overwrite.

Input:  experiments/lw600/data/run57_pairs_v1.json (the orchestrator's; side a = birth, side b = death).
Rule (plan, Items): with both tokenizers, within a pair the first tokens of the two answers differ, the first tokens of the two countries differ,
  and the first token of the EASY foil differs from both answers'. "First token" is the harness's rule (run53_probe.ctx_first: the token the
  harness scores, i.e. the word written as the continuation of the prompt by the old _cloze_fixed rule), checked in the context of BOTH questions
  of the pair (answers and EASY foil after each two-step prompt, countries after each first-step prompt). A pair that fails any of these is
  dropped (both questions), with its reasons written to run57_rows_v1.json. The first tokens of the options as written after "A. " / "B. "
  (run53_probe.opt_first) are logged beside, not used.
Outputs (new files, experiments/lw600/data/):
  run57_items_mh_v1.json    the two-step questions in the paper's multihop format ({"items": [{"name", "prompt", "target", "intermediates"}]}),
                            every surviving pair, rows in blocks of two pairs (side a of both, then side b of both); name = <pair_id>a / b
  run57_items_ps_v1.json    {"items": []} (the loader's second file, empty)
  run57_items22_v1.json     Run 22 style entries (id, prompt, answer, accept, bridge, bridge_accept, bridge_cloze = first-step prompt,
                            hop2_prompt_b = second-step prompt, fbp_disp = the pair's other answer, bp = the pair's other country)
  run57_foils_v1.json       Run 53's foil format: near = the pair's other answer, bridge_near = the pair's other country, same_bridge = the
                            EASY foil (the SAME-BRIDGE slot, so CH2SB in the harness is the plan's CH2-E)
  run57_forms_v1.json       accepted forms per two-step prompt: two_accept (the answer's), other_accept (the pair's other answer's)
  run57_foils_checked_v1.json  run53_probe.foil_table on these files with both tokenizers (the container recomputes its model's part)
  run57_rows_v1.json        pairs kept and dropped (reasons), the block row order, the CUE and MASK prompts, sha256 of every input and output
usage (device, local tokenizers, as run53_foilprep.py):
  PYTHONPATH=<ws>/references/jspace-preference-v1/src $HOME/tvenv11/bin/python experiments/lw600/run57_make_data.py [--src <json>] [--out <dir>]
  [--online]  (--online: tokenizers may be downloaded; used only by the CPU test in a scratch folder)
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
WS = HERE.parents[1]
SRC_DEFAULT = HERE / "data" / "run57_pairs_v1.json"
TOKS = {"qwen27": "Qwen/Qwen3.6-27B", "gemma27": "unsloth/gemma-3-27b-it"}
NAMES = {"mh": "run57_items_mh_v1.json", "ps": "run57_items_ps_v1.json", "items22": "run57_items22_v1.json", "foils": "run57_foils_v1.json",
         "forms": "run57_forms_v1.json", "checked": "run57_foils_checked_v1.json", "rows": "run57_rows_v1.json"}
MASK_WORDS = "this person"
CUE_TEMPLATE = "Fact: A city associated with {cue} is"
FIELDS_SIDE = ("rel", "place", "bridge", "bridge_accept", "answer", "accept", "prompt", "hop1_prompt", "hop2_prompt")


def _sha_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def block_rows(pair_ids: list) -> list:
    """rows in blocks of two pairs: side a of both, then side b of both (an odd last pair is a block of its own: a, b)"""
    out = []
    for k in range(0, len(pair_ids), 2):
        blk = pair_ids[k : k + 2]
        out += [p + "a" for p in blk] + [p + "b" for p in blk]
    return out


def same_half_ok(rows: list) -> bool:
    """both questions of every pair at row indices of the same parity (the harness's halves)"""
    par = {}
    for i, r in enumerate(rows):
        par.setdefault(r[:-1], set()).add(i % 2)
    return all(len(v) == 1 for v in par.values())


def validate(doc: dict) -> list:
    """schema problems of the item file (reported; a missing field stops the script)"""
    probs = []
    seen = set()
    for p in doc["pairs"]:
        pid = p.get("pair_id")
        if not pid or pid in seen:
            probs.append(f"pair id missing or repeated: {pid!r}")
        seen.add(pid)
        for s in ("a", "b"):
            for f in FIELDS_SIDE:
                if f not in p.get(s, {}):
                    probs.append(f"{pid}.{s}: field {f} missing")
        for f in ("cue", "easy_foil"):
            if f not in p:
                probs.append(f"{pid}: field {f} missing")
    return probs


def warnings_of(doc: dict) -> list:
    """things the plan's rules forbid that this script can see without a model (reported, nothing is dropped for them)"""
    import run53_probe as P53

    w = []
    prompts = set()
    for p in doc["pairs"]:
        pid, cue = p["pair_id"], p["cue"]
        for s in ("a", "b"):
            q = p[s]
            for f in ("prompt", "hop1_prompt", "hop2_prompt"):
                if q[f] != q[f].rstrip():
                    w.append(f"{pid}{s}: {f} ends in whitespace")
            if q["prompt"].count(cue) != 1:
                w.append(f"{pid}{s}: the cue occurs {q['prompt'].count(cue)} times in the two-step prompt (MASK needs exactly one)")
            if q["prompt"] in prompts:
                w.append(f"{pid}{s}: two-step prompt repeated")
            prompts.add(q["prompt"])
            for side2 in ("a", "b"):
                for form in p[side2]["accept"]:
                    for f in ("prompt", "hop1_prompt"):
                        if P53.word_in(form, q[f]):
                            w.append(f"{pid}{s}: accepted form {form!r} of side {side2}'s answer appears in {f}")
            if q["answer"] not in q["accept"]:
                w.append(f"{pid}{s}: the answer text is not among its accepted forms")
        if p["a"]["bridge"] == p["b"]["bridge"]:
            w.append(f"{pid}: the two countries are equal")
        if p["a"]["answer"].split()[0] == p["b"]["answer"].split()[0]:
            w.append(f"{pid}: the two capitals share their first word")
    return w


def tok_check(toks: dict, p: dict) -> tuple:
    """the plan's tokenizer checks for one pair. Returns (reasons, log)"""
    import run53_probe as P53

    a, b, ez = p["a"], p["b"], p["easy_foil"]["answer"]
    why, log = [], {}
    for mk, tk in toks.items():
        lg = {}
        for s, q in (("a", a), ("b", b)):
            fa = P53.ctx_first(tk, q["prompt"], q["answer"], a["answer"])
            fb = P53.ctx_first(tk, q["prompt"], q["answer"], b["answer"])
            fe = P53.ctx_first(tk, q["prompt"], q["answer"], ez)
            ca = P53.ctx_first(tk, q["hop1_prompt"], q["bridge"], a["bridge"])
            cb = P53.ctx_first(tk, q["hop1_prompt"], q["bridge"], b["bridge"])
            lg[s] = {"answer_a": list(fa), "answer_b": list(fb), "easy": list(fe), "country_a": list(ca), "country_b": list(cb)}
            if fa[0] == fb[0]:
                why.append(f"{mk}: first tokens of the two answers equal after the {s} prompt ({fa[1]!r})")
            if ca[0] == cb[0]:
                why.append(f"{mk}: first tokens of the two countries equal after the {s} first-step prompt ({ca[1]!r})")
            if fe[0] in (fa[0], fb[0]):
                why.append(f"{mk}: first token of the EASY foil equals an answer's after the {s} prompt ({fe[1]!r})")
        oa, ob, oe = P53.opt_first(tk, a["answer"]), P53.opt_first(tk, b["answer"]), P53.opt_first(tk, ez)
        lg["opt"] = {"a": list(oa), "b": list(ob), "easy": list(oe), "a_eq_b": oa[0] == ob[0], "easy_eq": oe[0] in (oa[0], ob[0])}
        log[mk] = lg
    return why, log


def build(doc: dict, toks: dict) -> dict:
    """all output documents (dicts) from the item file and the tokenizers"""
    import run53_probe as P53

    probs = validate(doc)
    if probs:
        raise SystemExit("item file schema: " + "; ".join(probs[:10]))
    kept, dropped, toklog = [], [], {}
    for p in doc["pairs"]:
        why, lg = tok_check(toks, p)
        toklog[p["pair_id"]] = lg
        if why:
            dropped.append({"pair_id": p["pair_id"], "why": why})
        else:
            kept.append(p)
    by = {p["pair_id"]: p for p in kept}
    rows = block_rows([p["pair_id"] for p in kept])
    mh, it22, foils, forms = [], [], [], {}
    for r in rows:
        pid, s = r[:-1], r[-1]
        p = by[pid]
        q, o = p[s], p["b" if s == "a" else "a"]
        mh.append({"name": r, "prompt": q["prompt"], "target": q["answer"], "intermediates": [q["bridge"]]})
        it22.append({"id": r, "pair_id": pid, "side": s, "task": "twohop", "prompt": q["prompt"], "answer": q["answer"], "accept": list(q["accept"]),
                     "bridge": q["bridge"], "bridge_accept": list(q["bridge_accept"]), "bridge_cloze": q["hop1_prompt"], "hop2_prompt_b": q["hop2_prompt"],
                     "fbp_disp": o["answer"], "fbp_accept": list(o["accept"]), "bp": o["bridge"]})
        foils.append({"id": r, "prompt": q["prompt"], "answer": q["answer"], "bridge": q["bridge"], "near": o["answer"],
                      "same_bridge": p["easy_foil"]["answer"], "bridge_near": o["bridge"], "kind": "run57 pair", "dropped": []})
        forms[q["prompt"].strip()] = {"two_accept": list(q["accept"]), "other_accept": list(o["accept"]), "pair_id": pid, "side": s}
    mh_doc = {"items": mh}
    ps_doc = {"items": []}
    tab = P53.foil_table(toks, mh, [], it22, foils, forms)
    pairs_out = []
    for p in kept:
        pairs_out.append({"pair_id": p["pair_id"], "cue": p["cue"], "family": p.get("family"),
                          "cue_prompt": CUE_TEMPLATE.format(cue=p["cue"]),
                          "mask_a": p["a"]["prompt"].replace(p["cue"], MASK_WORDS, 1), "mask_b": p["b"]["prompt"].replace(p["cue"], MASK_WORDS, 1),
                          "a": {k: p["a"][k] for k in FIELDS_SIDE}, "b": {k: p["b"][k] for k in FIELDS_SIDE}, "easy_foil": p["easy_foil"]})
    use_false = {pr: [s for s, u in e.get("use", {}).items() if not u] for pr, e in tab["items"].items()}
    rows_doc = {"version": "run57_rows_v1", "n_pairs_file": len(doc["pairs"]), "n_pairs_kept": len(kept), "pairs": pairs_out, "rows_all": rows,
                "same_half_all": same_half_ok(rows), "dropped": dropped, "warnings": warnings_of(doc), "tok_log": toklog,
                "foil_table_use_false": {k: v for k, v in use_false.items() if v}, "tokenizers": TOKS}
    return {"mh": mh_doc, "ps": ps_doc, "items22": {"version": "run57_items22_v1", "items": it22},
            "foils": {"version": "run57_foils_v1", "items": foils}, "forms": {"version": "run57_forms_v1", "items": forms},
            "checked": {"version": "run57_foils_checked_v1", **tab}, "rows": rows_doc}


def load_toks(online: bool) -> dict:
    import transformers
    from huggingface_hub import snapshot_download

    toks = {}
    for mk, rid in TOKS.items():
        pth = snapshot_download(rid, allow_patterns=["tokenizer*", "special_tokens_map.json", "*.model", "vocab*", "merges*"], local_files_only=not online)
        toks[mk] = transformers.AutoTokenizer.from_pretrained(pth)
    return toks


def main(argv):
    src = Path(argv[argv.index("--src") + 1]) if "--src" in argv else SRC_DEFAULT
    out = Path(argv[argv.index("--out") + 1]) if "--out" in argv else HERE / "data"
    dst = {k: out / v for k, v in NAMES.items()}
    for v in dst.values():
        if v.exists():
            raise SystemExit(f"{v} exists: not overwritten")
    sys.path[:0] = [str(HERE)]
    sys.modules["modal"] = None
    import run53_probe  # noqa: F401

    sys.modules.pop("modal", None)
    raw = src.read_bytes()
    doc = json.loads(raw)
    docs = build(doc, load_toks("--online" in argv))
    docs["rows"]["sha256"] = {"item_file": _sha_bytes(raw), "make_data": _sha_bytes((HERE / "run57_make_data.py").read_bytes()),
                              "run53_probe": _sha_bytes((HERE / "run53_probe.py").read_bytes())}
    docs["rows"]["item_file"] = str(src.name)
    order = ["mh", "ps", "items22", "foils", "forms", "checked"]
    for k in order:
        dst[k].write_text(json.dumps(docs[k], indent=1, sort_keys=True, ensure_ascii=False))
    docs["rows"]["sha256"]["outputs"] = {NAMES[k]: _sha_bytes(dst[k].read_bytes()) for k in order}
    dst["rows"].write_text(json.dumps(docs["rows"], indent=1, sort_keys=True, ensure_ascii=False))
    r = docs["rows"]
    print(f"pairs in the item file {r['n_pairs_file']}, kept {r['n_pairs_kept']}, dropped {len(r['dropped'])}; same half (all rows) {r['same_half_all']}")
    for d in r["dropped"]:
        print("  dropped", d["pair_id"], "; ".join(d["why"])[:300])
    for w in r["warnings"]:
        print("  warning", w)
    print("  foil_table use flags False:", r["foil_table_use_false"] or "none")
    print("  foil_table summary:", json.dumps(docs["checked"]["summary"]))
    for k in order + ["rows"]:
        print(f"wrote {dst[k].name} sha256 {_sha_bytes(dst[k].read_bytes())}")


if __name__ == "__main__":
    main(sys.argv[1:])
