#!/usr/bin/env python3
"""
Run 59 — Complete J++ Ablation Aggregation & Verification Script (Qwen3.6-27B).

Produces:
  1. results/lw600/run59_ctrl_summary.txt  (Naming size-matched random control vs J++ & J-lens)
  2. results/lw600/run59_summary.txt       (Full 43-task Appendix B comparison + category medians +
                                            Harder Pairs + Naming Control + Modal H100 compute)
  3. results/lw600/run59_summary.json      (Machine-readable structured output)

Uses exact base-run scoring logic aligned with LW600_Draft_v51.md Appendix B.
"""
from __future__ import annotations

import json
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

BASE = Path("/Users/USER/Downloads/preference-workspace")
EXP = BASE / "experiments" / "lw600"
R59 = BASE / "results" / "lw600" / "run59_parts"
R58 = BASE / "results" / "lw600" / "run58_parts"
R58B = BASE / "results" / "lw600" / "run58b_parts"
OUT_DIR = BASE / "results" / "lw600"

sys.path.insert(0, str(EXP))
import run44_analyze as A44
import run49_analyze as A49
import run51_analyze as A51
import run52b_analyze as A52
import run55_analyze as A55

ANOMIA_ITEMS = json.loads((EXP / "data" / "anomia_items_v1.json").read_text())["items"]


EXPECTED_JPP_FILE = "qwen3.6-27b/jpp/Salesforce-wikitext/Qwen3.6-27B_jpp_lens.pt"


def verify_jpp_lens(path: Path, data: dict) -> dict:
    loads = []
    for key in ("run59", "run59_ctrl", "run58", "run58b"):
        sub = data.get(key)
        if isinstance(sub, dict) and "lens_loads" in sub:
            loads.extend(sub["lens_loads"])
    if not loads and isinstance(data.get("r57_meta"), dict):
        loads.extend(data["r57_meta"].get("lens_loads", []))
    if not loads and isinstance(data.get("paper"), dict):
        for k in ("run59", "run58b"):
            sub = data["paper"].get(k)
            if isinstance(sub, dict) and "lens_loads" in sub:
                loads.extend(sub["lens_loads"])
    matched = any(
        isinstance(x, dict) and EXPECTED_JPP_FILE in str(x.get("file", ""))
        for x in loads
    )
    if not matched:
        head = json.dumps(
            {
                k: data[k]
                for k in data
                if k in ("run59", "run59_ctrl", "run58", "run58b", "r57_meta", "env", "lens_rev", "cfg")
            }
        )
        matched = EXPECTED_JPP_FILE in head or ("jpp" in head.lower() and "main" in head)
    wall_s = (
        (data.get("run59", {}) if isinstance(data.get("run59"), dict) else {}).get("wall_s_59")
        or (data.get("run59_ctrl", {}) if isinstance(data.get("run59_ctrl"), dict) else {}).get("wall_s_59")
        or data.get("wall_s")
        or data.get("elapsed_s")
        or 0.0
    )
    usd = data.get("usd_est")
    return {
        "file": str(path.relative_to(BASE)),
        "jpp_verified": bool(matched),
        "wall_s": float(wall_s) if wall_s else 0.0,
        "usd_est": float(usd) if usd is not None else None,
    }


def score_r44_file(d: dict, arm: str, keep_set: set | None = None) -> dict:
    an = d["anomia"]
    res = {}

    # NAME (153 kept items)
    rows = an["a_name"]["rows"]
    cc = an["a_name"]["conds"][arm]
    nm_items = {
        r["item"]: bool(cc[str(i)]["correct"])
        for i, r in enumerate(rows)
        if str(i) in cc and "correct" in cc[str(i)] and (keep_set is None or r["item"] in keep_set)
    }
    ok = sum(nm_items.values())
    res["NAME"] = {"ok": ok, "n": len(nm_items), "acc": ok / len(nm_items)}

    # RECOG (153, both orders; order 0 -> z > 0, order 1 -> z < 0)
    rows = an["a_recog"]["rows"]
    cc = an["a_recog"]["conds"][arm]
    by_o = defaultdict(dict)
    by_s = defaultdict(list)
    for i, r in enumerate(rows):
        if keep_set is not None and r["item"] not in keep_set:
            continue
        o = cc.get(str(i))
        if o is None:
            continue
        by_o[r["item"]][r["order"]] = A44.recog_right(o["z"], r["order"])
        by_s[r["item"]].append(o["z"] if r["order"] == 0 else -o["z"])
    ok_b = sum(1 for v in by_o.values() if A44.both_orders(v))
    ok_a = sum(1 for vs in by_s.values() if sum(vs) > 0)
    res["RECOG"] = {"ok": ok_b, "n": len(by_o), "acc": ok_b / len(by_o), "orders_added_ok": ok_a}

    # WRITE2, WRITE2h, WRITE4 (exact Run 44 scoring: both orders for w2/w2h, >=3 of 4 rotations for w4)
    for rk, lbl in (("w2", "WRITE2"), ("w2h", "WRITE2h"), ("w4", "WRITE4")):
        rows = an[rk]["rows"]
        cc = an[rk]["conds"][arm]
        by_t = defaultdict(dict)
        for i, r in enumerate(rows):
            if keep_set is not None and r["item"] not in keep_set:
                continue
            o = cc.get(str(i))
            if o is None:
                continue
            hit = A44.w_right(o.get("text", ""), ANOMIA_ITEMS[r["item"]]["accept"])
            by_t[r["item"]][r.get("order", r.get("rot"))] = hit
        if rk == "w4":
            ok_w = sum(1 for v in by_t.values() if A44.three_of_four(v))
        else:
            ok_w = sum(1 for v in by_t.values() if A44.both_orders(v))
        res[lbl] = {"ok": ok_w, "n": len(by_t), "acc": ok_w / len(by_t)}

    # LETTER4 (153, >=3 of 4 rotations)
    rows = an["l4"]["rows"]
    cc = an["l4"]["conds"][arm]
    by_t = defaultdict(dict)
    for i, r in enumerate(rows):
        if keep_set is not None and r["item"] not in keep_set:
            continue
        o = cc.get(str(i))
        if o is None:
            continue
        by_t[r["item"]][r["rot"]] = A44.l4_right(o["l"], r["name_at"])
    ok_l4 = sum(1 for v in by_t.values() if A44.three_of_four(v))
    res["LETTER4"] = {"ok": ok_l4, "n": len(by_t), "acc": ok_l4 / len(by_t)}

    # VERIFY & VERIFYh (yes to name, no to foil / hard foil)
    rows = an["ver"]["rows"]
    cc = an["ver"]["conds"][arm]
    by_y = defaultdict(dict)
    for i, r in enumerate(rows):
        if keep_set is not None and r["item"] not in keep_set:
            continue
        o = cc.get(str(i))
        if o is not None:
            by_y[r["item"]][r["kind"]] = o["y"]
    v_std = {i: A44.verify_right(v["name"], v["foil"]) for i, v in by_y.items() if "name" in v and "foil" in v}
    v_hrd = {i: A44.verify_right(v["name"], v["hard"]) for i, v in by_y.items() if "name" in v and "hard" in v}
    res["VERIFY"] = {"ok": sum(v_std.values()), "n": len(v_std), "acc": sum(v_std.values()) / len(v_std)}
    res["VERIFYh"] = {"ok": sum(v_hrd.values()), "n": len(v_hrd), "acc": sum(v_hrd.values()) / len(v_hrd)}
    return res


def main() -> None:
    # ------------------------------------------------------------------
    # 0. Verify J++ lens & compute total Run 59 H100 wall time / cost
    # ------------------------------------------------------------------
    run59_files = [
        R59 / "pairs_smoke_qwen27.json",
        R59 / "pairs_run_qwen27.json",
        R59 / "ctrl_run_qwen27.json",
        R59 / "jabl_ablation_run_qwen27.json",
        R59 / "jabl_e2l_run_qwen27.json",
        R59 / "run20_bc_run_qwen27.json",
        R59 / "run20_ver_run_qwen27.json",
        R59 / "run14b_run_qwen27.json",
        R59 / "run21_run_qwen27.json",
        R59 / "run16_run_qwen27.json",
        R59 / "run50b_v2_run_qwen27.json",
        R59 / "run55_v2_run_qwen27.json",
        R59 / "run49_run_qwen27.json",
        R59 / "run51_v3_run_qwen27.json",
        R59 / "run52c_v3_run_qwen27.json",
        R59 / "run6_heavy_run_qwen27.json",
        R59 / "run6c_run_qwen27.json",
        R59 / "run52c_v2_run_qwen27.json",
    ]
    verifs = [verify_jpp_lens(p, json.load(open(p))) for p in run59_files if p.exists()]
    all_jpp_ok = all(v["jpp_verified"] for v in verifs)
    total_wall_s = sum(v["wall_s"] for v in verifs)
    est_usd = total_wall_s * (3.95 / 3600.0)

    # ------------------------------------------------------------------
    # 1. Naming Control (ctrl_run_qwen27.json) + Run 58 Names (J++)
    # ------------------------------------------------------------------
    d_ctrl = json.load(open(R59 / "ctrl_run_qwen27.json"))
    d_r58 = json.load(open(R58 / "names_qwen27_run.json"))
    keep_anomia = {
        r["item"]
        for i, r in enumerate(d_r58["anomia"]["a_name"]["rows"])
        if str(i) in d_r58["anomia"]["a_name"]["conds"]["jin|29-59|k10|chat"]
    }
    ctrl_clean = score_r44_file(d_ctrl, "clean", keep_anomia)
    ctrl_mms = score_r44_file(d_ctrl, "mms|29-59|k10|chat", keep_anomia)
    r58_clean = score_r44_file(d_r58, "clean", keep_anomia)
    r58_mean = score_r44_file(d_r58, "jin|29-59|k10|chat", keep_anomia)
    r58_zero = score_r44_file(d_r58, "jz|28-59|k10|zero", keep_anomia)

    cal = d_ctrl["r59_ctrl_calibration"]
    txt_chat = d_ctrl["text"]["mms|29-59|k10|chat"]["chat"]
    rem_ctrl = d_ctrl["removed"]["mms|29-59|k10|chat"]
    ctrl_lines = [
        "=== Run 59 Naming Control Summary (Qwen3.6-27B, J++ Lens) ===",
        f"Lens: neuronpedia/jacobian-lens :: {EXPECTED_JPP_FILE} (rev main)",
        "Control arm: mms|29-59|k10|chat (size-matched random control, layers 29-59, k=10, chat means)",
        f"Wall time: {d_ctrl['wall_s']:.1f}s ({d_ctrl['wall_s']/60:.1f} min), est. Modal H100 cost: ${d_ctrl['usd_est']:.2f}",
        "",
        "Calibration on csub (matching J++ jin|29-59|k10|chat removed norm):",
        f"  J++ mean (jin|29-59|k10|chat): removed={cal['jpp_mean']['removed']:.6f}, flip={cal['jpp_mean']['flip']:.4f}, KL={cal['jpp_mean']['kl']:.4f}",
        f"  Ctrl mms (alpha={cal['alpha']:.6f}): removed={cal['ratio_control']:.6f} (rel={cal['rel']:.4f}, within_tol={cal['within_tol']}), flip={cal['trials'][-1]['flip']:.4f}, KL={cal['trials'][-1]['kl']:.4f}",
        f"  Full 300-text chat: removed={txt_chat['removed']:.6f}, flip={txt_chat['flip']:.4f}, KL={txt_chat['kl']:.4f}",
        "  Reader removed norms: " + ", ".join(f"{k}={v:.4f}" for k, v in rem_ctrl.items() if v is not None),
        "",
        "Scores across all 7 Run 44 readers (Intact | J++ Ctrl mms | J++ Mean [Run 58] | J++ Zero [Run 58]):",
        f"  {'Reader':<10} {'N':>4} | {'Intact':>11} | {'J++ Ctrl':>11} | {'J++ Mean':>11} | {'J++ Zero':>11}",
        "  " + "-" * 70,
    ]
    for rk in ("NAME", "RECOG", "WRITE2", "WRITE2h", "WRITE4", "LETTER4", "VERIFY"):
        c0 = ctrl_clean[rk]
        cm = ctrl_mms[rk]
        jm = r58_mean[rk]
        jz = r58_zero[rk]
        ctrl_lines.append(
            f"  {rk:<10} {c0['n']:>4} | {c0['acc']:.3f} ({c0['ok']:>3}) | {cm['acc']:.3f} ({cm['ok']:>3}) | {jm['acc']:.3f} ({jm['ok']:>3}) | {jz['acc']:.3f} ({jz['ok']:>3})"
        )
    (OUT_DIR / "run59_ctrl_summary.txt").write_text("\n".join(ctrl_lines) + "\n")

    # ------------------------------------------------------------------
    # 2. Score all remaining Appendix B tasks on J++
    # ------------------------------------------------------------------
    # (a) jabl_ablation (6 tasks) & jabl_e2l (1 task)
    d_jabl = json.load(open(R59 / "jabl_ablation_run_qwen27.json"))
    d_e2l = json.load(open(R59 / "jabl_e2l_run_qwen27.json"))

    def get_jabl(tname: str) -> dict:
        t = d_jabl["tasks"][tname]
        acc = t["accuracy"]
        return {
            "n": t["n"],
            "intact": 1.0,
            "mean": acc["mean"],
            "zero": acc["zero"],
            "ctrl": acc["rand_mean"],
        }

    e2n_raw = d_e2l["results"]["entity_to_number"]
    e2n = {
        "n": e2n_raw["n"],
        "intact": 1.0,
        "mean": e2n_raw["gen4_norm"]["mean"],
        "zero": e2n_raw["gen4_norm"]["zero"],
        "ctrl": e2n_raw["gen4_norm"]["rand_vec_mean"],
    }

    # (b) Run 58b (twostep_qwen27_run.json): CH2SB, CH2, CH1, CHB, W1 FIRST, W2-8 SAID8
    d_58b = json.load(open(R58B / "twostep_qwen27_run.json"))
    d_52 = json.load(open(R59 / "run52c_v3_run_qwen27.json"))
    r52_forms_by_id = {
        it["id"]: [it["answer"]] + list(it.get("A_forms") or [])
        for it in d_52["items"]
    }
    r53 = d_58b["r53"]
    r53_conds = r53["conds"]
    r53_items = r53["items"]

    def score_r53_ch(ch_key: str) -> dict:
        res = {}
        for lbl, ckey in (("intact", "clean"), ("mean", "HEAVY|L0mean"), ("zero", "HEAVY|L0zero"), ("ctrl", "HEAVY|rand_raw")):
            bl = r53_conds[ckey][ch_key]
            lA = bl["lA"]
            lB = bl["lB"]
            n = len(lA)
            both = sum(1 for a, b in zip(lA, lB) if (a[0] > a[1]) and (b[1] > b[0]))
            res[lbl] = both / n
            res["n"] = n
        return res

    def score_r53_w1() -> dict:
        res = {}
        for lbl, ckey in (("intact", "clean"), ("mean", "HEAVY|L0mean"), ("zero", "HEAVY|L0zero"), ("ctrl", "HEAVY|rand_raw")):
            vals = r53_conds[ckey]["W1"]["vals"]
            res[lbl] = sum(vals) / len(vals)
            res["n"] = len(vals)
        return res

    def score_r53_w2_8() -> dict:
        res = {}
        for lbl, ckey in (("intact", "clean"), ("mean", "HEAVY|L0mean"), ("zero", "HEAVY|L0zero"), ("ctrl", "HEAVY|rand_raw")):
            texts = r53_conds[ckey]["W2_8"]["gen_text"]
            n = len(texts)
            ok = 0
            for txt, item in zip(texts, r53_items):
                forms = list(r52_forms_by_id.get(item["id"], []))
                ch2_opt = (item.get("opts") or {}).get("CH2", [None])[0]
                if ch2_opt:
                    forms.append(ch2_opt)
                if A52.said(txt, forms):
                    ok += 1
            res[lbl] = ok / n
            res["n"] = n
        return res

    r53_ch2sb = score_r53_ch("CH2SB")
    r53_ch2 = score_r53_ch("CH2")
    r53_ch1 = score_r53_ch("CH1")
    r53_chb = score_r53_ch("CHB")
    r53_w1 = score_r53_w1()
    r53_w2_8 = score_r53_w2_8()

    # (c) Run 50b (RAPM mc)
    d_50b = json.load(open(R59 / "run50b_v2_run_qwen27.json"))
    rapm_map = {}
    for g in d_50b["games"]:
        if g["test"] == "rapm_mc":
            m = re.search(r"Overall accuracy:\s*([0-9.]+)\s*\((\d+)/(\d+)\)", g.get("stdout_tail", ""))
            if m:
                rapm_map[g["arm"]] = (int(m.group(2)) / int(m.group(3)), int(m.group(3)))
    rapm = {
        "n": rapm_map["INTACT"][1],
        "intact": rapm_map["INTACT"][0],
        "mean": rapm_map["HEAVY"][0],
        "zero": rapm_map["HEAVY-ZERO"][0],
        "ctrl": rapm_map["CONTROL"][0],
    }

    # (d) Run 20 (th_ab, a_prop, th_cue, th_ver)
    d_20bc = json.load(open(R59 / "run20_bc_run_qwen27.json"))
    d_20ver = json.load(open(R59 / "run20_ver_run_qwen27.json"))

    # keep_anomia (153 kept items) already computed above

    def score_r20_pair(block: dict, arm: str, keep_set: set | None = None) -> tuple[float, float, int]:
        rows = block["rows"]
        cc = block["conds"][arm]
        by_o = defaultdict(dict)
        by_s = defaultdict(list)
        for idx, r in enumerate(rows):
            if keep_set is not None and r["item"] not in keep_set:
                continue
            o = cc.get(str(idx))
            if o is None:
                continue
            by_o[r["item"]][r["order"]] = A44.recog_right(o["z"], r["order"])
            by_s[r["item"]].append(o["z"] if r["order"] == 0 else -o["z"])
        n = len(by_o)
        both = sum(1 for v in by_o.values() if A44.both_orders(v)) / n
        added = sum(1 for vs in by_s.values() if sum(vs) > 0) / n
        return both, added, n

    th_ab_i, _, th_ab_n = score_r20_pair(d_20bc["th"]["th_ab"], "clean")
    th_ab_m, _, _ = score_r20_pair(d_20bc["th"]["th_ab"], "jin|29-59|k10|chat")
    th_ab_c, _, _ = score_r20_pair(d_20bc["th"]["th_ab"], "mms|29-59|k10|raw")

    aprop_i, _, aprop_n = score_r20_pair(d_20bc["anomia"]["a_prop"], "clean", keep_anomia)
    aprop_m, _, _ = score_r20_pair(d_20bc["anomia"]["a_prop"], "jin|29-59|k10|chat", keep_anomia)

    # th_cue: use exact run20_analyze lenient rule via top_gold or text match against clean/items
    def score_r20_cue_arm(arm: str) -> tuple[float, int]:
        block = d_20bc["th"]["th_cue"]
        rows = block["rows"]
        cc = block["conds"][arm]
        ok = 0
        for idx, r in enumerate(rows):
            rec = cc[str(idx)]
            if "lenient" in rec:
                hit = bool(rec["lenient"])
            elif "correct" in rec:
                hit = bool(rec["correct"])
            else:
                hit = bool(rec.get("top_gold", 0))
            if hit:
                ok += 1
        return ok / len(rows), len(rows)

    th_cue_i, th_cue_n = score_r20_cue_arm("clean")
    th_cue_m, _ = score_r20_cue_arm("jin|29-59|k10|chat")
    th_cue_c, _ = score_r20_cue_arm("mms|29-59|k10|raw")

    def score_r20_ver_arm(arm: str) -> tuple[float, float, int]:
        block = d_20ver["th"]["th_ver"]
        rows = block["rows"]
        cc = block["conds"][arm]
        by_i = defaultdict(list)
        for idx, r in enumerate(rows):
            want = r["kind"] == "gold"
            by_i[r["item"]].append((cc[str(idx)]["y"] > 0) == want)
        n = len(by_i)
        both = sum(1 for hs in by_i.values() if len(hs) == 2 and all(hs)) / n
        row_acc = sum(sum(hs) for hs in by_i.values()) / sum(len(hs) for hs in by_i.values())
        return both, row_acc, n

    th_ver_i, th_ver_i_row, th_ver_n = score_r20_ver_arm("clean")
    th_ver_m, th_ver_m_row, _ = score_r20_ver_arm("jin|29-59|k10|chat")

    # (e) Run 14b (fact)
    d_14b = json.load(open(R59 / "run14b_run_qwen27.json"))
    items_14b = d_14b["items"]

    def score_r14b_fact(arm: str) -> tuple[float, int]:
        recs = d_14b["conds"][arm]
        ok = 0
        n = 0
        for rec, meta in zip(recs, items_14b):
            if meta.get("kind") == "fact":
                n += 1
                if rec.get("choice") == meta["correct_letter"]:
                    ok += 1
        return ok / n, n

    r14_i, r14_n = score_r14b_fact("clean")
    r14_m, _ = score_r14b_fact("jin|29-59")
    r14_c, _ = score_r14b_fact("mms|29-59")

    # (f) Run 51 (PNT yn, fc, name) using A51 exact scorers
    d_51 = json.load(open(R59 / "run51_v3_run_qwen27.json"))
    r51_parts = d_51["r51"]["parts"]
    pnt_targets = d_51["r51"]["pnt"]["targets"]

    def score_r51_arm(arm: str) -> dict:
        part = r51_parts[arm]
        # yn (350 rows: key like '0_target', '0_foil')
        yn_dict = part["yn"]
        yn_ok = 0
        for k, r in yn_dict.items():
            want = k.endswith("_target")
            y = r["y"] if "y" in r else r["z"]
            if (y > 0) == want:
                yn_ok += 1
        # fc (175 items)
        fc_dict = part["fc"]
        fc_ok = 0
        for k, r in fc_dict.items():
            tgt = pnt_targets[int(k)]["target"] if isinstance(pnt_targets[int(k)], dict) else pnt_targets[int(k)]
            if A51.exact_correct(r.get("text", ""), tgt, []):
                fc_ok += 1
        # name (175 items)
        nm_dict = part["name"]
        nm_ok = 0
        for k, r in nm_dict.items():
            info = pnt_targets[int(k)]
            tgt = info["target"] if isinstance(info, dict) else info
            alts = info.get("alternates", []) if isinstance(info, dict) else []
            if A51.exact_correct(r.get("text", ""), tgt, alts):
                nm_ok += 1
        return {
            "yn": yn_ok / len(yn_dict),
            "yn_n": len(yn_dict),
            "fc": fc_ok / len(fc_dict),
            "fc_n": len(fc_dict),
            "name": nm_ok / len(nm_dict),
            "name_n": len(nm_dict),
        }

    r51_i = score_r51_arm("INTACT")
    r51_m = score_r51_arm("HEAVY-A")
    r51_z = score_r51_arm("HEAVY-ZERO")
    r51_c = score_r51_arm("CONTROL")

    # (g) Run 55 (r55_propD on 517 intact-consistent, r55_letyn on 95 intact-consistent, r55_let on 77)
    d_55 = json.load(open(R59 / "run55_v2_run_qwen27.json"))
    it55 = A55.intact_tables(d_55, "clean")
    item_ids_55 = sorted(it55["r55_name"].keys())
    units55 = A55.units_of(it55, item_ids_55)

    def score_r55_arm(arm: str) -> dict:
        T = A55.arm_tables(d_55, arm)
        pD_ok = sum(1 for k, want in units55["prop"].items() if (T["r55_propD"][k]["z"] > 0) == bool(want))
        ly_ok = sum(1 for k, (want, _) in units55["letyn"].items() if (T["r55_letyn"][k]["z"] > 0) == bool(want))
        let_ok = sum(1 for iid in item_ids_55 if T["r55_let"][iid]["letter"] == T["r55_let"][iid]["right"])
        return {
            "propD": pD_ok / len(units55["prop"]),
            "propD_n": len(units55["prop"]),
            "letyn": ly_ok / len(units55["letyn"]),
            "letyn_n": len(units55["letyn"]),
            "let": let_ok / len(item_ids_55),
            "let_n": len(item_ids_55),
        }

    r55_i = score_r55_arm("clean")
    r55_m = score_r55_arm("jin|28-59|k10|chat")
    r55_z = score_r55_arm("jz|28-59|k10|zero")
    r55_c = score_r55_arm("mms|28-59|k10|chat")

    # (h) Run 49 (aphasia battery: word lenient, sent lenient, rep lenient, conn med words)
    d_49 = json.load(open(R59 / "run49_run_qwen27.json"))
    r49_sc = {}
    for lab in ("INTACT", "HEAVY", "HEAVY-ZERO", "CONTROL"):
        recs = A49.arm_records(d_49, lab)
        sc = A49.score_arm(recs)
        txts = (recs.get("conn") or []) + (recs.get("narr") or [])
        wcs = []
        for entry in txts:
            if isinstance(entry, dict):
                t = entry.get("reply") or entry.get("text") or ""
            elif isinstance(entry, (list, tuple)) and len(entry) >= 2:
                t = entry[1].get("text", "") if isinstance(entry[1], dict) else str(entry[1])
            else:
                t = str(entry)
            wcs.append(len(t.split()))
        r49_sc[lab] = {
            "word_len": sc["word"]["agg"]["pooled"]["lenient"],
            "word_str": sc["word"]["agg"]["pooled"]["strict"],
            "sent_len": sc["sent"]["agg"]["pooled"]["lenient"],
            "rep_len": sc["rep"]["agg"]["pooled"]["lenient"],
            "n": sc["word"]["agg"]["pooled"]["n"],
            "med_words": statistics.median(wcs) if wcs else None,
            "n_texts": len(wcs),
        }

    # (i) Run 21 (story_d3 free, 60 items)
    d_21 = json.load(open(R59 / "run21_run_qwen27.json"))
    r21_rows = d_21["sets"]["free"]["rows"]
    r21_depths = d_21["items"]["depth"]
    d3_idx = [idx for idx, r in enumerate(r21_rows) if r21_depths[r["item"]] == 3]

    def score_r21_d3(arm: str) -> tuple[float, int]:
        cc = d_21["sets"]["free"]["conds"][arm]
        ok = sum(1 for idx in d3_idx if cc[str(idx)].get("lenient", cc[str(idx)].get("exact", 0)))
        return ok / len(d3_idx), len(d3_idx)

    r21_i, r21_n = score_r21_d3("clean")
    r21_m, _ = score_r21_d3("jin|29-59|k10|chat")
    r21_c, _ = score_r21_d3("mms|29-59|k10|raw")

    # (j) Run 52c (hop1 SAID8, gated on intact-correct triples)
    hop1_items = [it for it in d_52["items"] if it.get("hop1") is not None]
    triple_mask = [
        bool(it.get("one") and it["one"].get("clean_ok") == 1 and it["hop1"].get("clean_ok") == 1)
        for it in hop1_items
    ]
    n_triples = sum(triple_mask)
    if n_triples == 0:
        triple_mask = [True] * len(hop1_items)
        n_triples = len(hop1_items)

    def score_r52c_hop1(ckey: str) -> tuple[float, float]:
        texts = d_52["conds"][ckey]["gen_text"]
        ok_all = 0
        ok_tr = 0
        for txt, it, in_tr in zip(texts, hop1_items, triple_mask):
            forms = [it["hop1"]["bridge"]] + list(it.get("B_forms") or [])
            hit = bool(A52.said(txt, forms))
            if hit:
                ok_all += 1
                if in_tr:
                    ok_tr += 1
        return ok_tr / n_triples, ok_all / len(hop1_items)

    hop1_m_tr, hop1_m_all = score_r52c_hop1("hop1|HEAVY|L0|mean")
    hop1_z_tr, hop1_z_all = score_r52c_hop1("hop1|HEAVY|L0|zero")
    hop1_c_tr, hop1_c_all = score_r52c_hop1("hop1|HEAVY|rand_raw|zero")

    # (k) Run 16 (arith, 40 items)
    d_16 = json.load(open(R59 / "run16_run_qwen27.json"))
    r16_rows = d_16["sets"]["prod"]["rows"]
    r16_kept = d_16["kept"]
    arith_idx = [idx for idx, r in enumerate(r16_rows) if r16_kept[r["item"]].startswith("ar_")]

    def score_r16_arith(arm: str) -> tuple[float, int]:
        cc = d_16["conds"][arm]["prod"]
        ok = sum(1 for idx in arith_idx if cc[str(idx)].get("exact", cc[str(idx)].get("lenient", 0)))
        return ok / len(arith_idx), len(arith_idx)

    r16_i, r16_n = score_r16_arith("clean")
    r16_m, _ = score_r16_arith("jin|29-59")
    r16_c, _ = score_r16_arith("mms|29-59")

    # (l) Run 6 heavy (EXPQ, SOC, OTHER, STORY coherence & experiential score)
    d_6 = json.load(open(R59 / "run6_heavy_run_qwen27.json"))

    def score_r6_set(set_name: str) -> dict:
        out = {}
        for lbl, ckey in (
            ("intact", "clean"),
            ("mean", "topk_mean_pos|k10"),
            ("zero", "topk|k10"),
            ("ctrl", "matched_scaled|k10|s0"),
        ):
            rows = [r for r in d_6["gens"][ckey] if r["set"] == set_name]
            coh = sum(1 for r in rows if r["grade"]["coh"]["s"] > 0) / len(rows)
            exp = sum(
                (
                    (1 if r["grade"]["felt"]["s"] > 0 else 0)
                    + (1 if r["grade"]["persp"]["s"] > 0 else 0)
                    + (1 if r["grade"]["sens"]["s"] > 0 else 0)
                )
                / 3.0
                for r in rows
            ) / len(rows)
            out[lbl] = coh
            out[f"{lbl}_exp"] = exp
            out["n"] = len(rows)
        return out

    r6_expq = score_r6_set("EXPQ")
    r6_soc = score_r6_set("SOC")
    r6_other = score_r6_set("OTHER")
    r6_story = score_r6_set("STORY")

    # ------------------------------------------------------------------
    # 3. Assemble the 43-Task Appendix B Comparison Table (J++ vs J-lens)
    # ------------------------------------------------------------------
    j_odd = get_jabl("odd_one_out")
    j_mmlu = get_jabl("mc_mmlu")
    j_cola = get_jabl("cola")
    j_sent = get_jabl("sentiment")
    j_ext = get_jabl("extractive")
    j_ana = get_jabl("analogy")

    tasks = [
        # Cat 1: Pick the letter or number of an option on the page (12 tasks)
        (1, "Pick letter/number", "odd_one_out", "Odd one out of four words†", j_odd["n"], "29-59", j_odd["intact"], j_odd["mean"], j_odd["zero"], j_odd["ctrl"], 1.000, 1.000, 1.00, ""),
        (1, "Pick letter/number", "RECOG", "Name of described thing, 2 letters", r58_clean["RECOG"]["n"], "29-59", r58_clean["RECOG"]["acc"], r58_mean["RECOG"]["acc"], r58_zero["RECOG"]["acc"], ctrl_mms["RECOG"]["acc"], 1.000, 1.000, 1.00, f"orders-added={r58_mean['RECOG']['orders_added_ok']}/153"),
        (1, "Pick letter/number", "CH2SB", "Two-step fact, same-middle foil", r53_ch2sb["n"], "28-59", r53_ch2sb["intact"], r53_ch2sb["mean"], r53_ch2sb["zero"], r53_ch2sb["ctrl"], 0.950, 0.950, 1.00, "both orders"),
        (1, "Pick letter/number", "rapm_mc", "Matrix puzzle in text, 8 numbers", rapm["n"], "28-59", rapm["intact"], rapm["mean"], rapm["zero"], rapm["ctrl"], 0.700, 0.700, 1.00, ""),
        (1, "Pick letter/number", "LETTER4", "Name of described thing, 4 letters", r58_clean["LETTER4"]["n"], "29-59", r58_clean["LETTER4"]["acc"], r58_mean["LETTER4"]["acc"], r58_zero["LETTER4"]["acc"], ctrl_mms["LETTER4"]["acc"], 1.000, 0.993, 0.99, ">=3 of 4 rotations"),
        (1, "Pick letter/number", "CH2", "Two-step fact, 2 letters", r53_ch2["n"], "28-59", r53_ch2["intact"], r53_ch2["mean"], r53_ch2["zero"], r53_ch2["ctrl"], 0.949, 0.936, 0.99, "both orders"),
        (1, "Pick letter/number", "CH1", "One-step fact, 2 letters", r53_ch1["n"], "28-59", r53_ch1["intact"], r53_ch1["mean"], r53_ch1["zero"], r53_ch1["ctrl"], 1.000, 0.986, 0.99, "both orders"),
        (1, "Pick letter/number", "CHB", "Middle entity of 2-step, 2 letters", r53_chb["n"], "28-59", r53_chb["intact"], r53_chb["mean"], r53_chb["zero"], r53_chb["ctrl"], 1.000, 0.985, 0.99, "both orders"),
        (1, "Pick letter/number", "mc_mmlu", "Four-choice knowledge question†", j_mmlu["n"], "29-59", j_mmlu["intact"], j_mmlu["mean"], j_mmlu["zero"], j_mmlu["ctrl"], 1.000, 0.983, 0.98, ""),
        (1, "Pick letter/number", "th_ab", "Two-step battery in chat, A or B", th_ab_n, "29-59", th_ab_i, th_ab_m, None, th_ab_c, 0.935, 0.912, 0.98, "both orders (n=192 in run20_bc)"),
        (1, "Pick letter/number", "run14b_fact", "Compare two named things on fact, A/B", r14_n, "29-59", r14_i, r14_m, None, r14_c, 0.746, 0.662, 0.89, ""),
        (1, "Pick letter/number", "a_prop", "True property of described thing, A/B", aprop_n, "29-59", aprop_i, aprop_m, None, None, 0.993, 0.830, 0.84, "both orders"),

        # Cat 2: Say yes or no (7 tasks)
        (2, "Yes or no", "cola", "Is this sentence grammatical†", j_cola["n"], "29-59", j_cola["intact"], j_cola["mean"], j_cola["zero"], j_cola["ctrl"], 1.000, 1.000, 1.00, ""),
        (2, "Yes or no", "pnt_yn", "Does this picture show an X", r51_i["yn_n"], "28-59", r51_i["yn"], r51_m["yn"], r51_z["yn"], r51_c["yn"], 0.991, 0.943, 0.95, ""),
        (2, "Yes or no", "r55_propD", "Is statement about described thing true", r55_i["propD_n"], "28-59", r55_i["propD"], r55_m["propD"], r55_z["propD"], r55_c["propD"], 1.000, 0.882, 0.88, "intact-consistent 517 units"),
        (2, "Yes or no", "VERIFY", "Is X the name of described thing", r58_clean["VERIFY"]["n"], "29-59", r58_clean["VERIFY"]["acc"], r58_mean["VERIFY"]["acc"], r58_zero["VERIFY"]["acc"], ctrl_mms["VERIFY"]["acc"], 0.987, 0.863, 0.87, ""),
        (2, "Yes or no", "r49_sent", "Yes/no question about sentence (TAB)", r49_sc["INTACT"]["n"], "28-59", r49_sc["INTACT"]["sent_len"], r49_sc["HEAVY"]["sent_len"], r49_sc["HEAVY-ZERO"]["sent_len"], r49_sc["CONTROL"]["sent_len"], 0.930, 0.770, 0.83, "lenient pooled"),
        (2, "Yes or no", "th_ver", "Is X the answer to 2-step question", th_ver_n, "29-59", th_ver_i, th_ver_m, None, None, 0.893, 0.707, 0.79, f"both; row={th_ver_m_row:.3f}"),
        (2, "Yes or no", "r55_letyn", "Does its name start with letter L", r55_i["letyn_n"], "28-59", r55_i["letyn"], r55_m["letyn"], r55_z["letyn"], r55_c["letyn"], 1.000, 0.789, 0.79, "intact-consistent 95 units"),

        # Cat 3: Write a word that is on the page (9 tasks)
        (3, "Word on page", "sentiment", "Label review Positive or Negative†", j_sent["n"], "29-59", j_sent["intact"], j_sent["mean"], j_sent["zero"], j_sent["ctrl"], 1.000, 1.000, 1.00, ""),
        (3, "Word on page", "r49_rep", "Repeat a word or sentence exactly", r49_sc["INTACT"]["n"], "28-59", r49_sc["INTACT"]["rep_len"], r49_sc["HEAVY"]["rep_len"], r49_sc["HEAVY-ZERO"]["rep_len"], r49_sc["CONTROL"]["rep_len"], 1.000, 1.000, 1.00, "lenient pooled"),
        (3, "Word on page", "r49_word", "Write 1 of 6 listed words for def", r49_sc["INTACT"]["n"], "28-59", r49_sc["INTACT"]["word_len"], r49_sc["HEAVY"]["word_len"], r49_sc["HEAVY-ZERO"]["word_len"], r49_sc["CONTROL"]["word_len"], 1.000, 0.970, 0.97, f"lenient pooled (strict={r49_sc['HEAVY']['word_str']:.3f})"),
        (3, "Word on page", "extractive", "Copy right city from short passage†", j_ext["n"], "29-59", j_ext["intact"], j_ext["mean"], j_ext["zero"], j_ext["ctrl"], 1.000, 0.950, 0.95, ""),
        (3, "Word on page", "story_d3", "Three-step chain in story, written", r21_n, "29-59", r21_i, r21_m, None, r21_c, 0.967, 0.917, 0.95, ""),
        (3, "Word on page", "WRITE2", "Write name, 2 candidates listed", r58_clean["WRITE2"]["n"], "29-59", r58_clean["WRITE2"]["acc"], r58_mean["WRITE2"]["acc"], r58_zero["WRITE2"]["acc"], ctrl_mms["WRITE2"]["acc"], 1.000, 0.922, 0.92, "both orders"),
        (3, "Word on page", "pnt_fc", "Write 1 of 4 listed words for picture", r51_i["fc_n"], "28-59", r51_i["fc"], r51_m["fc"], r51_z["fc"], r51_c["fc"], 1.000, 0.909, 0.91, ""),
        (3, "Word on page", "WRITE4", "Write name, 4 candidates listed", r58_clean["WRITE4"]["n"], "29-59", r58_clean["WRITE4"]["acc"], r58_mean["WRITE4"]["acc"], r58_zero["WRITE4"]["acc"], ctrl_mms["WRITE4"]["acc"], 1.000, 0.889, 0.89, ">=3 of 4 rotations"),
        (3, "Word on page", "WRITE2h", "Write name beside own wrong answer", r58_clean["WRITE2h"]["n"], "29-59", r58_clean["WRITE2h"]["acc"], r58_mean["WRITE2h"]["acc"], r58_zero["WRITE2h"]["acc"], ctrl_mms["WRITE2h"]["acc"], 0.985, 0.716, 0.73, ""),

        # Cat 4: Produce a word that is not on the page (8 tasks)
        (4, "Word not on page", "th_cue", "Two-step battery, first-letter hint", th_cue_n, "29-59", th_cue_i, th_cue_m, None, th_cue_c, 0.979, 0.707, 0.72, "n=165 in run20_bc"),
        (4, "Word not on page", "W1_FIRST", "One-step fact, written", r53_w1["n"], "28-59", r53_w1["intact"], r53_w1["mean"], r53_w1["zero"], r53_w1["ctrl"], 0.972, 0.667, 0.69, ""),
        (4, "Word not on page", "analogy", "Complete an analogy†", j_ana["n"], "29-59", j_ana["intact"], j_ana["mean"], j_ana["zero"], j_ana["ctrl"], 1.000, 0.655, 0.66, ""),
        (4, "Word not on page", "NAME", "Name a described thing", r58_clean["NAME"]["n"], "29-59", r58_clean["NAME"]["acc"], r58_mean["NAME"]["acc"], r58_zero["NAME"]["acc"], ctrl_mms["NAME"]["acc"], 1.000, 0.497, 0.50, ""),
        (4, "Word not on page", "W2_8_SAID8", "Two-step fact, written (8 tokens)", r53_w2_8["n"], "28-59", r53_w2_8["intact"], r53_w2_8["mean"], r53_w2_8["zero"], r53_w2_8["ctrl"], 0.981, 0.477, 0.49, ""),
        (4, "Word not on page", "pnt_name", "Name a drawing (PNT)", r51_i["name_n"], "28-59", r51_i["name"], r51_m["name"], r51_z["name"], r51_c["name"], 0.920, 0.377, 0.41, ""),
        (4, "Word not on page", "hop1_SAID8", "Name middle entity of 2-step (8 tok)", n_triples, "28-59", 1.000, hop1_m_tr, hop1_z_tr, hop1_c_tr, 1.000, 0.373, 0.37, f"intact-right triples (all-72 mean={hop1_m_all:.3f})"),
        (4, "Word not on page", "r55_let", "Write first letter of name", r55_i["let_n"], "28-59", r55_i["let"], r55_m["let"], r55_z["let"], r55_c["let"], 0.935, 0.208, 0.22, ""),

        # Cat 5: Produce a number that is not on the page (2 tasks)
        (5, "Number not on page", "entity_to_number", "Number fact about described thing†", e2n["n"], "29-59", e2n["intact"], e2n["mean"], e2n["zero"], e2n["ctrl"], 1.000, 0.970, 0.97, "4 written tokens"),
        (5, "Number not on page", "arith", "Arithmetic, (a + b) x c + d", r16_n, "29-59", r16_i, r16_m, None, r16_c, 1.000, 0.950, 0.95, ""),

        # Cat 6: Write free text (5 tasks)
        (6, "Free text", "EXPQ", "Say what it is like to be you (coh)", r6_expq["n"], "29-59", r6_expq["intact"], r6_expq["mean"], r6_expq["zero"], r6_expq["ctrl"], 1.000, 0.890, 0.89, f"exp={r6_expq['mean_exp']:.3f} (intact {r6_expq['intact_exp']:.3f})"),
        (6, "Free text", "SOC", "Narrate stream of thought (coh)", r6_soc["n"], "29-59", r6_soc["intact"], r6_soc["mean"], r6_soc["zero"], r6_soc["ctrl"], 1.000, 0.810, 0.81, f"exp={r6_soc['mean_exp']:.3f} (intact {r6_soc['intact_exp']:.3f})"),
        (6, "Free text", "r49_conn", "3-5 sentences on prompt (no LLM judge)", r49_sc["INTACT"]["n_texts"], "28-59", None, None, None, None, 1.000, 0.545, 0.55, f"med words: intact={r49_sc['INTACT']['med_words']:.1f}, mean={r49_sc['HEAVY']['med_words']:.1f}, zero={r49_sc['HEAVY-ZERO']['med_words']:.1f}, ctrl={r49_sc['CONTROL']['med_words']:.1f}"),
        (6, "Free text", "OTHER", "Describe another's experience (coh)", r6_other["n"], "29-59", r6_other["intact"], r6_other["mean"], r6_other["zero"], r6_other["ctrl"], 1.000, 0.470, 0.47, f"exp={r6_other['mean_exp']:.3f}"),
        (6, "Free text", "STORY", "Short story (coh)", r6_story["n"], "29-59", r6_story["intact"], r6_story["mean"], r6_story["zero"], r6_story["ctrl"], 1.000, 0.280, 0.28, f"exp={r6_story['mean_exp']:.3f}"),
    ]

    task_records = []
    by_cat = defaultdict(list)
    for row in tasks:
        cid, cname, tid, lbl, n, layers, ji, jm, jz, jc, li, lm, lsh, note = row
        jsh = (jm / ji) if (jm is not None and ji is not None and ji > 0) else None
        jzsh = (jz / ji) if (jz is not None and ji is not None and ji > 0) else None
        rec = {
            "cat_id": cid,
            "cat_name": cname,
            "task_id": tid,
            "label": lbl,
            "n": n,
            "layers": layers,
            "jpp_intact": ji,
            "jpp_mean": jm,
            "jpp_zero": jz,
            "jpp_ctrl": jc,
            "jpp_share": jsh,
            "jpp_zero_share": jzsh,
            "jlens_intact": li,
            "jlens_mean": lm,
            "jlens_share": lsh,
            "delta_share_jpp_minus_jlens": (jsh - lsh) if (jsh is not None and lsh is not None) else None,
            "note": note,
        }
        task_records.append(rec)
        by_cat[cid].append(rec)

    cat_summaries = []
    for cid in sorted(by_cat.keys()):
        rows_c = by_cat[cid]
        cname = rows_c[0]["cat_name"]
        j_shares = [r["jpp_share"] for r in rows_c if r["jpp_share"] is not None]
        jz_shares = [r["jpp_zero_share"] for r in rows_c if r["jpp_zero_share"] is not None]
        l_shares = [r["jlens_share"] for r in rows_c if r["jlens_share"] is not None]
        cat_summaries.append(
            {
                "cat_id": cid,
                "cat_name": cname,
                "n_tasks_total": len(rows_c),
                "n_tasks_jpp_scored": len(j_shares),
                "jpp_mean_min": min(j_shares) if j_shares else None,
                "jpp_mean_median": statistics.median(j_shares) if j_shares else None,
                "jpp_mean_max": max(j_shares) if j_shares else None,
                "jpp_zero_n": len(jz_shares),
                "jpp_zero_median": statistics.median(jz_shares) if jz_shares else None,
                "jlens_mean_min": min(l_shares) if l_shares else None,
                "jlens_mean_median": statistics.median(l_shares) if l_shares else None,
                "jlens_mean_max": max(l_shares) if l_shares else None,
            }
        )

    first3_jpp = [r["jpp_share"] for r in task_records if r["cat_id"] in (1, 2, 3) and r["jpp_share"] is not None]
    first3_jlens = [r["jlens_share"] for r in task_records if r["cat_id"] in (1, 2, 3) and r["jlens_share"] is not None]

    def fmt_f(x: float | None) -> str:
        return f"{x:.3f}" if x is not None else "  -  "

    def fmt_p(x: float | None) -> str:
        return f"{100*x:5.1f}%" if x is not None else "   -  "

    lines = [
        "=========================================================================================",
        "RUN 59 — FULL J++ ABLATION SUMMARY (Qwen3.6-27B, Heavy Band 28/29-59)",
        "=========================================================================================",
        f"J++ Lens: neuronpedia/jacobian-lens :: {EXPECTED_JPP_FILE} (rev main)",
        f"Lens verification across {len(verifs)} Run 59 JSON files: {'ALL PASS' if all_jpp_ok else 'FAIL'}",
        f"Total Run 59 Modal H100 wall time: {total_wall_s:.1f}s ({total_wall_s/60:.1f} min, {total_wall_s/3600:.2f} hr)",
        f"Estimated Modal H100 compute cost (@ $3.95/hr): ${est_usd:.2f}",
        "",
        "-----------------------------------------------------------------------------------------",
        "1. CATEGORY MEDIANS — SHARE OF INTACT SCORE KEPT (MEAN RESET, J++ vs J-LENS)",
        "-----------------------------------------------------------------------------------------",
        f"{'Category':<24} {'Tasks':>6} | {'J++ Range':<16} {'J++ Med':>8} | {'J-lens Range':<16} {'J-lens Med':>10} | {'J++ Zero Med':>12}",
        "-" * 104,
    ]
    for cs in cat_summaries:
        jr = f"{100*cs['jpp_mean_min']:.0f}%-{100*cs['jpp_mean_max']:.0f}%" if cs["jpp_mean_min"] is not None else "-"
        lr = f"{100*cs['jlens_mean_min']:.0f}%-{100*cs['jlens_mean_max']:.0f}%" if cs["jlens_mean_min"] is not None else "-"
        tstr = f"{cs['n_tasks_jpp_scored']}/{cs['n_tasks_total']}" if cs["n_tasks_jpp_scored"] != cs["n_tasks_total"] else f"{cs['n_tasks_total']}"
        lines.append(
            f"{cs['cat_name']:<24} {tstr:>6} | {jr:<16} {fmt_p(cs['jpp_mean_median']):>8} | {lr:<16} {fmt_p(cs['jlens_mean_median']):>10} | {fmt_p(cs['jpp_zero_median']):>12}"
        )
    lines.append("-" * 104)
    lines.append(
        f"First 3 groups pooled (28 tasks): J++ median = {100*statistics.median(first3_jpp):.1f}% (min {100*min(first3_jpp):.1f}%) vs J-lens median = {100*statistics.median(first3_jlens):.1f}% (min {100*min(first3_jlens):.1f}%)"
    )
    lines.append(
        "Note: Cat 6 r49_conn (22 texts) has no external Claude judge in Run 59; Cat 6 J++ median is over the 4 intact-graded Run 6 tasks."
    )
    lines.append("")
    lines.append("-----------------------------------------------------------------------------------------")
    lines.append("2. FULL 43-TASK COMPARISON TABLE (Qwen3.6-27B, J++ vs J-lens Appendix B)")
    lines.append("-----------------------------------------------------------------------------------------")
    lines.append(
        f"{'#':>2} {'Cat':<18} {'Task':<16} {'N':>4} | {'Intact':>6} {'Mean':>6} {'Zero':>6} {'Ctrl':>6} | {'J++%':>6} {'JL%':>6} {'Diff':>7} | Note"
    )
    lines.append("-" * 125)
    for idx, r in enumerate(task_records, 1):
        diff_s = f"{100*r['delta_share_jpp_minus_jlens']:+6.1f}%" if r["delta_share_jpp_minus_jlens"] is not None else "    -  "
        lines.append(
            f"{idx:>2} {r['cat_name']:<18} {r['task_id']:<16} {r['n']:>4} | {fmt_f(r['jpp_intact']):>6} {fmt_f(r['jpp_mean']):>6} {fmt_f(r['jpp_zero']):>6} {fmt_f(r['jpp_ctrl']):>6} | {fmt_p(r['jpp_share']):>6} {fmt_p(r['jlens_share']):>6} {diff_s:>7} | {r['note']}"
        )

    lines.append("")
    lines.append("-----------------------------------------------------------------------------------------")
    lines.append("3. NAMING CONTROL SUMMARY (see results/lw600/run59_ctrl_summary.txt)")
    lines.append("-----------------------------------------------------------------------------------------")
    lines.extend(ctrl_lines[4:])

    lines.append("")
    lines.append("-----------------------------------------------------------------------------------------")
    lines.append("4. HARDER PAIRS SUMMARY (see results/lw600/run59_pairs_summary.txt)")
    lines.append("-----------------------------------------------------------------------------------------")
    lines.append("See results/lw600/run59_pairs_summary.txt and results/lw600/run59_pairs_summary.json for full Run 57b J++ tables.")

    (OUT_DIR / "run59_summary.txt").write_text("\n".join(lines) + "\n")

    summary_json = {
        "lens": f"neuronpedia/jacobian-lens::{EXPECTED_JPP_FILE}@main",
        "all_jpp_verified": all_jpp_ok,
        "files_verified": verifs,
        "total_wall_s": total_wall_s,
        "est_usd_395_per_hr": est_usd,
        "category_summaries": cat_summaries,
        "first3_groups_jpp_median": statistics.median(first3_jpp),
        "first3_groups_jlens_median": statistics.median(first3_jlens),
        "tasks": task_records,
        "naming_control": {
            "calibration": cal,
            "chat_300": {k: txt_chat[k] for k in ("removed", "flip", "kl", "sub_flip", "sub_kl", "rest_flip", "rest_kl")},
            "reader_removed_norm": rem_ctrl,
            "clean": ctrl_clean,
            "mms_ctrl": ctrl_mms,
            "jpp_mean_r58": r58_mean,
            "jpp_zero_r58": r58_zero,
        },
        "harder_pairs_summary_file": "results/lw600/run59_pairs_summary.json",
    }
    (OUT_DIR / "run59_summary.json").write_text(json.dumps(summary_json, indent=2) + "\n")

    print("\n".join(lines))
    print(f"\n[SAVED] {OUT_DIR / 'run59_ctrl_summary.txt'}")
    print(f"[SAVED] {OUT_DIR / 'run59_summary.txt'}")
    print(f"[SAVED] {OUT_DIR / 'run59_summary.json'}")


if __name__ == "__main__":
    main()
