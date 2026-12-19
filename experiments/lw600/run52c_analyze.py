"""Run 52c analysis: the merged analysis of Run 52b (LW600_prereg_run52b.md, addenda 1 and 2). /usr/bin/python3, stdlib and numpy only. Everything is run52b_analyze.py's
(imported unchanged); this file only merges the two calls and adds the provenance and determinism prints.
Each condition is taken from Run 52c where Run 52c completed it (complete flag set, all rows done), otherwise from Run 52b where Run 52b completed it; a condition whose
record is incomplete in a call is never taken from that call. Missing conditions are NOT RUN. The streams (rows, targets, clean_ok, clean eight-token texts) of the two calls
must be equal (printed). Determinism check (report only; the 52c values are used): on the conditions that exist and are complete in both calls, items whose first-token value
differs, items whose eight-token text differs, largest accuracy difference.
usage: /usr/bin/python3 experiments/lw600/run52c_analyze.py [--no-write]
Writes results/lw600/run52c_summary.txt / .json, run52c_peritem.json, and (via run52b_analyze) results/lw600/run52b_judge/replies_blind.jsonl and run52b_private/key.json (refused if they exist).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run52b_analyze as B  # noqa: E402

A = B.A
RES = B.RES
WS = B.WS
say = B.say


def done_cond(v) -> bool:
    return bool(v.get("complete", True)) and all(x is not None for x in v["vals"]) and all(x is not None for x in (v.get("gen_text") or [None]))


def merge(mk: str, rb: dict, rc: dict):
    exp = [f"{s}|{b}|{a}|{t}" for b in B.MODELS[mk]["bands"] for s in B.STREAMS for a, t in (("L0", "zero"), ("rand_raw", "zero"), ("L0", "mean"))]
    conds, prov = {}, {}
    for c in exp:
        if c in rc["conds"] and done_cond(rc["conds"][c]):
            conds[c], prov[c] = rc["conds"][c], "run52c"
        elif c in rb["conds"] and done_cond(rb["conds"][c]):
            conds[c], prov[c] = rb["conds"][c], "run52b"
        else:
            prov[c] = "NOT RUN"
    sb, sc_ = rb["streams"], rc["streams"]
    same = {s: all(sb[s].get(k) == sc_[s].get(k) for k in ("row_item", "tgt", "clean_ok", "gen_clean", "gen_clean_text")) for s in B.STREAMS}
    missing = [c for c in exp if prov[c] == "NOT RUN"]
    r = dict(rc)
    r["conds"] = conds
    r["done"] = bool(rb.get("done")) and bool(rc.get("done"))
    r["errors"] = {**(rb.get("errors") or {}), **(rc.get("errors") or {})}
    r["skipped"] = [[c, "NOT RUN"] for c in missing]
    r["wall_s"] = (rb.get("wall_s") or 0) + (rc.get("wall_s") or 0)
    r["items"] = rc["items"] if rc["items"] == rb["items"] else rc["items"]
    return r, prov, same, rb["items"] == rc["items"]


def determinism(rb: dict, rc: dict) -> dict:
    out = {"conds": {}, "max_first_items": 0, "max_text_items": 0, "max_acc": 0.0}
    for c, v in rc["conds"].items():
        if c in rb["conds"] and done_cond(v) and done_cond(rb["conds"][c]):
            w = rb["conds"][c]
            nf = sum(1 for a, b in zip(v["vals"], w["vals"]) if a != b)
            nt = sum(1 for a, b in zip(v["gen_text"], w["gen_text"]) if a != b)
            da = abs(v["acc"] - w["acc"])
            out["conds"][c] = {"first_items": nf, "text_items": nt, "acc_absdiff": da}
            out["max_first_items"] = max(out["max_first_items"], nf)
            out["max_text_items"] = max(out["max_text_items"], nt)
            out["max_acc"] = max(out["max_acc"], da)
    return out


def main(argv) -> None:
    write = "--no-write" not in argv
    F = B.load_forms(WS / "experiments" / "lw600" / "data" / "run52b_forms_v2.json")
    B.OUT.clear()
    say("Run 52c analysis: Run 52b's pre-registered readings (LW600_prereg_run52b.md, addenda 1 and 2) on the merged set of Run 52b and Run 52c")
    res = {"models": {}, "provenance": {}, "determinism": {}}
    runs, peritem = {}, {}
    for mk in ("qwen27", "gemma27"):
        pb = RES / "run52b_parts" / f"{mk}_run_r52b.json"
        pc = RES / "run52c_parts" / f"{mk}_run_r52c.json"
        if not pb.exists() or not pc.exists():
            say(f"\n################ {B.MODELS[mk]['label']}: missing results file ({pb.name} {pb.exists()}, {pc.name} {pc.exists()}) -> not analysed")
            continue
        rb, rc = json.loads(pb.read_text()), json.loads(pc.read_text())
        r, prov, same, items_same = merge(mk, rb, rc)
        res["provenance"][mk] = prov
        say(f"\n== {B.MODELS[mk]['label']}: where each condition comes from (run52c / run52b / NOT RUN)")
        for b in B.MODELS[mk]["bands"]:
            say(f"  {b:8s} " + "; ".join(f"{s}|{a}|{t}: {prov[f'{s}|{b}|{a}|{t}']}" for s in B.STREAMS for a, t in (("L0", "zero"), ("rand_raw", "zero"), ("L0", "mean"))))
        say(f"  streams of the two calls equal (rows, targets, clean_ok, clean texts): {same}; items equal: {items_same}")
        det = determinism(rb, rc)
        res["determinism"][mk] = det
        say(f"  determinism check (report only; 52c values used): {len(det['conds'])} conditions in both calls; largest number of items with a different first-token value {det['max_first_items']}, "
            f"with a different eight-token text {det['max_text_items']}; largest accuracy difference {det['max_acc']:.4f}")
        for c, d in det["conds"].items():
            say(f"    {c:26s} first-token items differing {d['first_items']}, text items differing {d['text_items']}, |acc diff| {d['acc_absdiff']:.4f}")
        refp = RES / "run52_parts" / f"{mk}_run_r52.json"
        ref = json.loads(refp.read_text()) if refp.exists() else None
        m, TR, sc = B.analyze_model(mk, r, ref, F, False)
        res["models"][mk] = m
        runs[mk] = (r, TR, sc)
        pi = {}
        for c, v in r["conds"].items():
            s, b, a, t = c.split("|")
            for k, it in enumerate(r["streams"][s]["row_item"]):
                pi.setdefault(b, {}).setdefault(f"{a}|{t}", {}).setdefault(s, {})[r["items"][it]["id"]] = {"text": v["gen_text"][k], "first": v["vals"][k], "said8": sc["cond"][c][k], "from": prov[c]}
        for s in B.STREAMS:
            for k, it in enumerate(r["streams"][s]["row_item"]):
                pi.setdefault("clean", {}).setdefault(s, {})[r["items"][it]["id"]] = {"text": r["streams"][s]["gen_clean_text"][k], "first": r["streams"][s]["clean_ok"][k], "said8": int(sc[s]["clean"][k])}
        peritem[mk] = pi
    B.blind_and_names(res, runs, F, write)
    B.readings(res)
    if write:
        (RES / "run52c_summary.txt").write_text("\n".join(B.OUT) + "\n")
        (RES / "run52c_summary.json").write_text(json.dumps(res, indent=1, default=str))
        (RES / "run52c_peritem.json").write_text(json.dumps(peritem))
        print("wrote results/lw600/run52c_summary.txt / .json / run52c_peritem.json")


if __name__ == "__main__":
    main(sys.argv[1:])
