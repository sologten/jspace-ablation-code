"""CPU test of Run 53c (run53c_probe.py, run53c_analyze.py). No GPU, no Modal, nothing is spawned.

  (0) structure: Run 53b's insertions plus the two of Run 53c apply once each; the patched main only adds lines to Run 53's (the one changed
      line is the condition); the end-of-call shuffle sits after the condition loop.
  (A) addendum 3's test, no model: for EVERY kept item of BOTH models (the kept items and stream rows of Run 52's production calls, the same
      harness and filter), the item-information block of the patched main (taken from the patched source text and executed as it is) is run on
      the real checked foil file, with the real tokenizers for the harness targets; then every choice stream's row construction is walked for
      the full production item set (source-stream rows, foil use, the option pair, the appended tokens). Must raise on Run 53b's block (the
      KeyError of the failed call) and pass on Run 53c's. Counts of items without a NEAR / SAME-BRIDGE / bridge foil and in neither source.
  (B) tiny Qwen model, ALL 149 candidates kept (test_keep_all), no conditions, no full_clean: _run53c builds every item's information and every
      choice batch of the whole item set without error (the real code path); the same with Run 53b's code raises the KeyError.
  (C) tiny model, the end-of-call shuffled W2 (test flag): present for every row, its first written token equals its greedy token, and on CPU
      its first-token values equal the L0 mean W2 of the same band in the normal layout.
usage: OMP_NUM_THREADS=4 PYTHONPATH=<ws>/references/jspace-preference-v1/src:<ws>/references/jspace-preference-v1/external/jacobian-lens \\
       $HOME/tvenv11/bin/python experiments/lw600/run53c_cputest.py --part 0|A|B|C [--model qwen27|gemma27] [--code 53b|53c]
"""
from __future__ import annotations

import json
import sys
import textwrap
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
WS = HERE.parents[1]
SRC = WS / "references" / "jspace-preference-v1" / "src"
RES = WS / "results" / "lw600"
fails: list = []


def check(name, ok, extra=""):
    print(("PASS " if ok else "FAIL ") + name + (f"  {extra}" if extra else ""), flush=True)
    if not ok:
        fails.append(name)


def _opt(name, default):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


def load():
    sys.path[:0] = [str(HERE), str(SRC)]
    sys.modules["modal"] = None
    import run53c_probe as P

    sys.modules.pop("modal", None)
    return P


def part0(P):
    sys.path[:0] = [str(HERE)]
    import run53b_cputest as TB

    ms, fs = P.patched_sources()
    import inspect

    bad = TB.only_adds(inspect.getsource(P.P53._r53_main), ms, (("_r53_main(", "_r53_main_b("), ("        if e is not None:", "        if e is not None and e.get(\"has_foils\"):  # R53c fix (addendum 3): entries without foils have no option fields")))
    check("(0) the 53c-patched main only adds lines to Run 53's, apart from the one condition", not bad, str(bad[:3]))
    check("(0) the fix and the end-of-call shuffle are in the source; the shuffle comes after the condition loop", 'if e is not None and e.get("has_foils"):' in ms
          and ms.index("_R53C_END(ST, R, log)") > ms.index("for cname in order:") and ms.index("_R53C_END(ST, R, log)") < ms.index("QCACHE.clear()"))


def info_block(src: str) -> str:
    """the item-information block of the patched main, as text"""
    i = src.index("    rows_meta = []\n")
    j = src.index('    R["items"] = ', i)
    return textwrap.dedent(src[i:j])


def toks():
    import transformers
    from huggingface_hub import snapshot_download

    out = {}
    for mk, rid in (("qwen27", "Qwen/Qwen3.6-27B"), ("gemma27", "unsloth/gemma-3-27b-it")):
        out[mk] = transformers.AutoTokenizer.from_pretrained(snapshot_download(rid, allow_patterns=["tokenizer*", "special_tokens_map.json", "*.model"], local_files_only=True))
    return out


def partA(P):
    D = SRC / "jsp" / "data"
    H = P.P53.harness_items(json.loads((D / "lens-eval-multihop.json").read_text())["items"], json.loads((D / "probe-swap.json").read_text())["items"])
    by_id = {}
    for p, h in H.items():
        by_id.setdefault(h["id"], []).append(p)
    checked = json.loads((HERE / "data" / "run53_foils_checked_v1.json").read_text())
    ent_by_p = checked["items"]
    OLD = P.P34.import_old(str(WS / P.P34.OLD_REL))
    new_block = info_block(P.patched_sources()[0])
    old_block = info_block(P.P53B.patched_sources()[0])
    TK = toks()
    for mk in ("gemma27", "qwen27"):
        tok = TK[mk]
        lm = types.SimpleNamespace(tok=tok)
        r52 = json.loads((RES / "run52_parts" / f"{mk}_run_r52.json").read_text())
        kept = []
        for it in r52["items"]:
            ps = by_id.get(it["id"]) or []
            if len(ps) != 1:
                raise RuntimeError(f"{mk}: id {it['id']} maps to {len(ps)} prompts")
            fed, tid = OLD._cloze_fixed(lm, ps[0], H[ps[0]]["answer"])
            kept.append({"id": it["id"], "prompt": ps[0], "target": int(tid), "B": it["B_ids"]})
        check(f"(A) {mk}: {len(kept)} kept items rebuilt; harness targets equal Run 52's", [k["target"] for k in kept] == [it["target"] for it in r52["items"]])
        res = {}
        for name, blk in (("53b", old_block), ("53c", new_block)):
            ns = {"kept": kept, "ent_by_p": ent_by_p, "model_key": mk}
            try:
                exec(blk, ns)
                res[name] = ("ok", ns["rows_meta"])
            except Exception as e:  # noqa: BLE001
                res[name] = (f"{type(e).__name__}: {e}", None)
        check(f"(A) {mk}: Run 53b's item-information block fails on the full item set (as the production call did)", res["53b"][0].startswith("KeyError"), res["53b"][0])
        check(f"(A) {mk}: Run 53c's block builds the information of every kept item", res["53c"][0] == "ok", res["53c"][0])
        if res["53c"][1] is None:
            continue
        rm = res["53c"][1]
        # walk every choice stream's row construction on the production rows
        st = r52["streams"]
        n_rows, bad = {}, []
        for s, (src, field, _) in P.P53.CH_STREAMS.items():
            cnt = 0
            for i, j in enumerate(st[src]["row_item"]):
                m = rm[j]
                if not m["use"].get(s):
                    continue
                corr, foil = m["opts"][s]
                if not (isinstance(corr, str) and isinstance(foil, str) and corr and foil):
                    bad.append((s, m["id"]))
                    continue
                for o in (0, 1):
                    a, b = (corr, foil) if o == 0 else (foil, corr)
                    ids = tok(P.P53.APP_TEXT.format(a=a, b=b), add_special_tokens=False).input_ids
                    if len(ids) < 8:
                        bad.append((s, m["id"], "short"))
                cnt += 1
            n_rows[s] = cnt
        w2r = sum(1 for m in rm if "W2R_tok" in m)
        nofoil = sum(1 for m in rm if not (ent_by_p.get(m["prompt"]) or {}).get("has_foils"))
        nonear = sum(1 for m in rm if not m["use"].get("CH2"))
        nosb = sum(1 for m in rm if not m["use"].get("CH2SB"))
        rules = {}
        for m in rm:
            e = ent_by_p.get(m["prompt"]) or {}
            rr = e.get("rule") if e.get("has_foils") else "neither (no foils)"
            rules[rr] = rules.get(rr, 0) + 1
        check(f"(A) {mk}: every choice row of the production item set has a two-option pair and appended tokens", not bad, str(bad[:5]))
        print(f"    {mk}: kept {len(rm)}; rows CH2 {n_rows['CH2']}, CH2SB {n_rows['CH2SB']}, CH1 {n_rows['CH1']} (of {st['one']['n']} second-hop rows), CHB {n_rows['CHB']} "
              f"(of {st['hop1']['n']} first-hop rows), W2R {w2r}; kept items without foils {nofoil}, without a usable NEAR foil {nonear}, without a usable "
              f"SAME-BRIDGE foil {nosb}; by source {rules}")


def tiny_setup(P, mk):
    import torch

    import jsp.lm as JL

    P34 = P.P34
    OLD = P34.import_old(str(WS / P34.OLD_REL))
    orig = JL.LM
    JL.LM = lambda model_id, *a, **k: orig(model_id, device="cpu", dtype=torch.float32)
    g = torch.Generator().manual_seed(1)
    nl = 63 if mk == "qwen27" else 62
    jac = {l: (torch.eye(64) + 0.5 * torch.randn(64, 64, generator=g) / 8).float() for l in range(nl)}
    fake = types.SimpleNamespace(jacobians=jac, source_layers=sorted(jac))
    OLD._load_lens = lambda *a, **k: (fake, "fake-lens")
    OLD.MODELS[mk] = dict(OLD.MODELS[mk], model_id="/tmp/r20_tiny" if mk == "qwen27" else "/tmp/r47_tiny")
    out = Path(f"/tmp/r53_cpu_{mk}")
    D = SRC / "jsp" / "data"
    paths = {"mh": str(D / "lens-eval-multihop.json"), "ps": str(D / "probe-swap.json"), "items22": str(WS / P34.ITEMS22_REL), "results": str(out / "vol53c"),
             "old_res": str(WS / P34.OLD_RES_REL)}
    return {"tag": "_cpu53c", "t_max": 1e9, "t_hard": 1e9, "test_keep_all": True, "paths": paths, "old_path": str(WS / P34.OLD_REL),
            "paths53": {"foils": str(out / "foils.json"), "checked": str(out / "checked.json")}}


class _Vol:
    def reload(self):
        pass

    def commit(self):
        pass


def partB(P, mk, code):
    # conds53: one name that is not a condition (an empty list would fall back to the smoke order); its error is ignored below
    cfg = dict(tiny_setup(P, mk), smoke_n=149, conds53=["none|L0mean"], full_clean=False)
    try:
        r = P._run53c(mk, "smoke", cfg, _Vol(), _Vol()) if code == "53c" else P.P53B._run53b(mk, "smoke", cfg, _Vol(), _Vol())
    except Exception as e:  # noqa: BLE001
        r = {"errors": {"raised": f"{type(e).__name__}: {e}"}, "r53": {"errors": {}}}
    R = r["r53"]
    errs = {k: v[-300:] for k, v in R["errors"].items() if k != "none|L0mean"}
    nrow = {s: len(v[0]) for s, v in (R.get("ch_rows") or {}).items()}
    if code == "53c":
        check(f"(B) {mk} tiny, all 149 candidates: Run 53c builds the information of every item and every choice batch ({nrow})", not errs and len(R.get("items", [])) == 149
              and all(v > 0 for v in nrow.values()), str(errs)[:600])
    else:
        e = str(r.get("errors")) + str(errs)
        check(f"(B) {mk} tiny, all 149 candidates: Run 53b's code stops at the item information (KeyError 'answer_opt')", "answer_opt" in e or not R.get("items"), e[:300])


def partC(P, mk):
    band = P.END_BAND[mk]
    cfg = dict(tiny_setup(P, mk), smoke_n=4, conds53=[f"{band}|L0mean"], full_clean=False, test_end_shuffle=True)
    r = P._run53c(mk, "smoke", cfg, _Vol(), _Vol())
    R = r["r53"]
    es = R.get("end_shuffle") or {}
    n = r["streams"]["two"]["n"]
    check(f"(C) {mk} tiny: end-of-call shuffled W2 present for every row, no error", not R["errors"] and len(es.get("vals") or []) == n and None not in es["vals"], str(R["errors"])[:400])
    check(f"(C) {mk} tiny: its first written token is its greedy token", all(es["gen"][i][0] == es["pred"][i] for i in range(n)))
    check(f"(C) {mk} tiny: on CPU its first-token values equal the normal-layout L0 mean W2 of {band}", es["vals"] == R["conds"][f"{band}|L0mean"]["W2"]["vals"],
          f"{es['vals']} {R['conds'][f'{band}|L0mean']['W2']['vals']}")


def main() -> None:
    part = _opt("--part", "0")
    P = load()
    if part == "0":
        part0(P)
    elif part == "A":
        partA(P)
    elif part == "B":
        partB(P, _opt("--model", "qwen27"), _opt("--code", "53c"))
    elif part == "C":
        partC(P, _opt("--model", "qwen27"))
    print(f"\n{len(fails)} failure(s): {fails}" if fails else "\nALL PASS")


if __name__ == "__main__":
    main()
