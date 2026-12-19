"""Run 53: the pre-registered automatic foil checks, before any model call. Writes experiments/lw600/data/run53_foils_checked_v1.json from
experiments/lw600/data/run53_foils_v1.json (the orchestrator's foil file, not changed), the paper's two item files, run22_items_v1.json and
run52b_forms_v2.json (accepted forms: Run 22 accept where the item has an entry, else the paper's answer; addendum rule 6). Refuses to overwrite.
The checks are run53_probe.foil_table (one function, also used by the container, which recomputes its own model's tokenizer part and refuses to run
on a mismatch). Tokenizers: Qwen/Qwen3.6-27B and unsloth/gemma-3-27b-it (the local copies of the tokenizers; the container checks Gemma's
against google/gemma-3-27b-it's), local files only.
usage: PYTHONPATH=<ws>/references/jspace-preference-v1/src $HOME/tvenv11/bin/python experiments/lw600/run53_foilprep.py
"""
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
WS = HERE.parents[1]
D = WS / "references" / "jspace-preference-v1" / "src" / "jsp" / "data"
SRC = {"foils": HERE / "data" / "run53_foils_v1.json", "items22": HERE / "data" / "run22_items_v1.json", "forms": HERE / "data" / "run52b_forms_v2.json",
       "mh": D / "lens-eval-multihop.json", "ps": D / "probe-swap.json"}
DST = HERE / "data" / "run53_foils_checked_v1.json"
TOKS = {"qwen27": "Qwen/Qwen3.6-27B", "gemma27": "unsloth/gemma-3-27b-it"}


def main():
    if DST.exists():
        raise SystemExit(f"{DST} exists: not overwritten")
    sys.path[:0] = [str(HERE)]
    sys.modules["modal"] = None
    import run53_probe as P

    sys.modules.pop("modal", None)
    import transformers
    from huggingface_hub import snapshot_download

    toks = {}
    for mk, rid in TOKS.items():
        pth = snapshot_download(rid, allow_patterns=["tokenizer*", "special_tokens_map.json", "*.model", "vocab*", "merges*"], local_files_only=True)
        toks[mk] = transformers.AutoTokenizer.from_pretrained(pth)
    fd = json.loads(SRC["foils"].read_text())
    foils = fd["items"] if isinstance(fd, dict) else fd  # the orchestrator's file: {"version", "doc", "n", "items": [...]}
    tab = P.foil_table(toks, json.loads(SRC["mh"].read_text())["items"], json.loads(SRC["ps"].read_text())["items"],
                       json.loads(SRC["items22"].read_text())["items"], foils, json.loads(SRC["forms"].read_text())["items"])
    doc = {"version": "run53_foils_checked_v1", "doc": "Run 53 automatic foil checks (LW600_prereg_run53.md, addendum 1), per harness prompt and stream; "
           "written by run53_foilprep.py with run53_probe.foil_table before any model call. use[stream] = the foil may be used in that stream.",
           "sha256": {k: hashlib.sha256(v.read_bytes()).hexdigest() for k, v in SRC.items()},
           "foils_sha256": hashlib.sha256(SRC["foils"].read_bytes()).hexdigest(),
           "probe_sha256": hashlib.sha256((HERE / "run53_probe.py").read_bytes()).hexdigest(), "tokenizers": TOKS, **tab}
    DST.write_text(json.dumps(doc, indent=1, sort_keys=True))
    print(json.dumps(tab["summary"], indent=1))
    print("unmatched foils:", tab["unmatched_foils"][:10])
    reasons = {}
    for p, e in tab["items"].items():
        for s, w in (e.get("why") or {}).items():
            for x in w:
                reasons[(s, x.split(" (")[0])] = reasons.get((s, x.split(" (")[0]), 0) + 1
    for k in sorted(reasons):
        print(f"  {k[0]:6s} {reasons[k]:3d}  {k[1]}")
    print(f"wrote {DST.name} sha256 {hashlib.sha256(DST.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()
