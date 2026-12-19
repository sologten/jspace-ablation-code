"""Run 54: the fixed lists of the pre-registration (LW600_prereg_run54.md), written before any Run 54 model call, and the reference
records the in-container checks compare with. Runs on the device with /usr/bin/python3 (stdlib + numpy). Writes NEW files only:
  experiments/lw600/data/run54_items_v1.json   the 77-item choosing half (seed 54) and the reported half, the dose ladders, extension
                                                doses, targets (Run 49's naming), tolerances, the seed rule, the Run 49 texts that the
                                                judges re-rate (all 22 HEAVY, 22 LATE, 22 HEAVY-ZERO, 11 INTACT drawn with seed 54)
  experiments/lw600/data/run54_refs_v1.json    per-item reference records (Run 49 CONTROL and HEAVY naming, HEAVY's short subtests;
                                                Run 24 dis k8 / k16 on 29-59 naming; Run 50b INTACT and HEAVY matrices by choice)
Refuses to overwrite either file.
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
WS = HERE.parents[1]
DATA = HERE / "data"
RES = WS / "results" / "lw600"
OUT_ITEMS = DATA / "run54_items_v1.json"
OUT_REFS = DATA / "run54_refs_v1.json"
SEED = 54


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> None:
    for p in (OUT_ITEMS, OUT_REFS):
        if p.exists():
            raise SystemExit(f"{p} exists; not overwritten")
    keep = json.loads((DATA / "run15_keep_items.json").read_text())["keep_items"]
    r49p = RES / "run49_parts" / "qwen27_run_r49.json"
    r49 = json.loads(r49p.read_text())
    if sorted(keep) != sorted(r49["items"]["keep_items"]):
        raise SystemExit("keep list differs from Run 49's")
    A = r49["anomia"]["a_name"]
    rows = A["rows"]

    def acc(nm):
        c = A["conds"][nm]
        v = [int(o["correct"]) for j, o in c.items() if rows[int(j)]["item"] in set(keep)]
        return sum(v), len(v)

    tgt = {}
    for key, nm in (("mean_28_59", "jin|28-59|k10|chat"), ("mean_48_59", "jin|48-59|k10|chat"), ("zero_28_59", "jz|28-59|k10|zero")):
        r_, n_ = acc(nm)
        tgt[key] = {"value": r_ / n_, "right": r_, "n": n_, "run49_arm": nm}
    rng = np.random.default_rng(SEED)
    ks = sorted(int(i) for i in keep)
    choose = sorted(int(x) for x in rng.choice(ks, 77, replace=False))
    report = [i for i in ks if i not in set(choose)]
    # Run 49 texts re-rated: the connected texts and narratives of INTACT in Run 49's order (conn rows, then narr rows)
    it49 = json.loads((DATA / "run49_items_v1.json").read_text())
    tids = [r["id"] for r in it49["sets"]["conn"]] + [r["id"] for r in it49["sets"]["narr"]]
    if len(tids) != 22:
        raise SystemExit("expected 22 texts per arm")
    pick = sorted(int(x) for x in np.random.default_rng(SEED).choice(len(tids), 11, replace=False))
    items = {
        "version": 1,
        "prereg": "LW600_prereg_run54.md",
        "seed": SEED,
        "keep_items": ks,
        "half_choose_items": choose,
        "half_report_items": report,
        "half_rule": "numpy.random.default_rng(54).choice(sorted keep_items, 77, replace=False), sorted; the other 76 are reported",
        "targets": tgt,
        "targets_note": "Run 49's naming (first word right) on the 153 kept items, exact fractions (the pre-registration rounds them to 0.484, 0.719, 0.268)",
        "searches": {
            "N28": {"lesion": "RAND-NOISE", "mode": "mms", "band": "28-59", "targets": ["mean_28_59", "zero_28_59"], "ladder": [2, 4, 8, 16, 32],
                    "ext_hi": [64, 128], "ext_lo": [1.41, 1], "integer": False},
            "N48": {"lesion": "RAND-NOISE", "mode": "mms", "band": "48-59", "targets": ["mean_48_59"], "ladder": [2, 4, 8, 16, 32],
                    "ext_hi": [64, 128], "ext_lo": [1.41, 1], "integer": False},
            "B28": {"lesion": "RAND-BASIS", "mode": "dis", "band": "28-59", "targets": ["mean_28_59", "zero_28_59"], "ladder": [16, 24, 32, 48, 64, 96],
                    "ext_hi": [144, 216], "ext_lo": [12, 8], "integer": True},
        },
        "tol_step": 0.08,
        "tol_accept": 0.10,
        "max_gm_steps_per_target": 5,
        "seed_rule": ("seed s of RAND-NOISE: the harness's mms seed with the stream raised by 10000 * s (seed 0 is the harness's own seed, Run 49's "
                      "CONTROL); seed s of RAND-BASIS: the rotation R2._rotation(D, s, layer) (seed 1 is Run 20's dis_s1). Further naming seeds at a "
                      "chosen dose: 1 and 2. Stage-2 seed repeat: seed 1"),
        "judge_rerate": {"HEAVY": tids, "LATE": tids, "HEAVY-ZERO": tids, "INTACT": [tids[i] for i in pick],
                         "rule": "INTACT: numpy.random.default_rng(54).choice(22, 11, replace=False) over Run 49's 22 text ids in item order (conn, narr)"},
        "sources": {"run49": {"path": str(r49p.relative_to(WS)), "sha256": sha(r49p)}, "keep": {"path": "experiments/lw600/data/run15_keep_items.json",
                    "sha256": sha(DATA / "run15_keep_items.json")}},
    }
    # ---- references for the in-container checks
    refs = {"version": 1, "naming": {}, "short": {}, "matrices": {}}
    for key, nm in (("CONTROL_r49", "mms|28-59|k10|chat"), ("HEAVY_r49", "jin|28-59|k10|chat")):
        refs["naming"][key] = {j: {"correct": int(o["correct"]), "text": o.get("text")} for j, o in A["conds"][nm].items()}
    for sn in ("r49_word", "r49_sent", "r49_rep"):
        c = r49["anomia"][sn]["conds"]["jin|28-59|k10|chat"]
        refs["short"][sn] = {j: o.get("text_raw") for j, o in c.items()}
    r24p = RES / "run24_parts" / "qwen27_run_b.json"
    r24 = json.loads(r24p.read_text())
    if r24["anomia"]["a_name"]["rows"] != rows or r24["anomia"]["a_name"]["les_idx"] != A["les_idx"]:
        raise SystemExit("Run 24's naming set differs from Run 49's")
    for kd in (8, 16):
        nm = f"dis|29-59|kd{kd}|chat"
        refs["naming"][f"dis{kd}_r24"] = {j: {"correct": int(o["correct"]), "text": o.get("text")} for j, o in r24["anomia"]["a_name"]["conds"][nm].items()}
    for arm, f in (("INTACT", "run_r50b_c0.json"), ("HEAVY", "run_r50b_c1.json")):
        d = json.loads((RES / "run50b_parts" / f).read_text())
        g = [x for x in d["games"] if x["test"] == "rapm_mc" and x["arm"] == arm]
        if len(g) != 1:
            raise SystemExit(f"Run 50b {arm} rapm_mc: {len(g)} games")
        m = g[0]["metrics"]
        refs["matrices"][arm] = {"per_item": m["per_item"], "n_correct": m["n_correct"], "choice_per_turn": m["choice_per_turn"],
                                 "choice_correct": m["choice_correct"], "source": f"results/lw600/run50b_parts/{f}"}
    refs["sources"] = {"run49": sha(r49p), "run24": sha(r24p)}
    OUT_ITEMS.write_text(json.dumps(items, indent=1))
    OUT_REFS.write_text(json.dumps(refs))
    print(json.dumps({"targets": tgt, "n_choose": len(choose), "n_report": len(report), "intact_rerate": items["judge_rerate"]["INTACT"]}, indent=1))
    print("sha256", OUT_ITEMS.name, sha(OUT_ITEMS))
    print("sha256", OUT_REFS.name, sha(OUT_REFS))


if __name__ == "__main__":
    main()
