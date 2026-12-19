"""Analyze lw600 Run 61 (tiny-story passage test on the 96 born/died pairs of Run 57b).

Computes exact Run 57b metrics (D, d, mean_Delta, s, PC_all, PC_C2, pc, C, DR, sr, median letter mass) with 10,000-draw
bootstrap 95% CIs (wider of pair bootstrap and cluster-by-side-b-capital bootstrap, seed 57), plus:
  - No-passage replication check against Run 57b
  - Sentence-order balance check (bd vs db) and recency/primacy effect
  - Hypothesis 1: True-passage rescue vs no_passage (paired bootstrap CIs)
  - Hypothesis 2: Swapped-passage deficit vs true_passage & 4-way pair outcome breakdown
    (both_passage, both_realworld, const_born_cap, const_died_cap), negative-Delta rate,
    and correlation with real-world clean strength.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

N_BOOT = 10000
BOOT_SEED = 57


def _ci(vals: np.ndarray) -> tuple[float, float]:
    vals = vals[np.isfinite(vals)]
    if len(vals) == 0:
        return (float("nan"), float("nan"))
    return (float(np.quantile(vals, 0.025)), float(np.quantile(vals, 0.975)))


def boot_wider(stat_fn, n_pairs: int, clusters: list[str], seed: int = BOOT_SEED, n_boot: int = N_BOOT) -> tuple[float, float]:
    """Wider of pair bootstrap and cluster bootstrap (exact Run 57b rule)."""
    rng = np.random.default_rng(seed)
    idx_pair = rng.integers(0, n_pairs, size=(n_boot, n_pairs))
    v_pair = np.array([stat_fn(idx) for idx in idx_pair], dtype=float)
    lo_p, hi_p = _ci(v_pair)

    uniq_c = sorted(set(clusters))
    c_to_idx = [np.array([i for i, c in enumerate(clusters) if c == u], dtype=int) for u in uniq_c]
    nc = len(uniq_c)
    c_draws = rng.integers(0, nc, size=(n_boot, nc))
    v_cl = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        idx = np.concatenate([c_to_idx[c] for c in c_draws[b]])
        v_cl[b] = stat_fn(idx)
    lo_c, hi_c = _ci(v_cl)
    return (min(lo_p, lo_c), max(hi_p, hi_c))


def extract_pair_arrays(res: dict, arm: str, stream_name: str, pair_ids: list[str]) -> dict:
    """Extract pair-aligned arrays (ma, mb, delta, mass, ra, rb, rdelta, w_acc) for a single stream or averaged pair."""
    if stream_name == "true_avg":
        a1 = extract_pair_arrays(res, arm, "true_bd", pair_ids)
        a2 = extract_pair_arrays(res, arm, "true_db", pair_ids)
        return _avg_pair_arrays(a1, a2)
    if stream_name == "swap_avg":
        a1 = extract_pair_arrays(res, arm, "swap_bd", pair_ids)
        a2 = extract_pair_arrays(res, arm, "swap_db", pair_ids)
        return _avg_pair_arrays(a1, a2)

    rows = res["rows_meta"][stream_name]
    ch = res["conds"][arm]["streams"][stream_name]["CH2"]
    w2 = res["conds"][arm]["streams"][stream_name].get("W2")

    by_p: dict[str, dict[str, dict]] = {}
    for i, r in enumerate(rows):
        lA, lB = ch["lA"][i], ch["lB"][i]
        pA, pB = ch["pA"][i], ch["pB"][i]
        m = (lA[0] - lB[0]) + (lB[1] - lA[1])
        masses = [pA[0] + pB[0], pA[1] + pB[1]]
        r_w2 = (w2["lt"][i] - w2["ln"][i]) if (w2 is not None and w2["lt"][i] is not None) else float("nan")
        w_ok = int(w2["top_corr"][i]) if (w2 is not None and w2["top_corr"][i] is not None) else -1
        by_p.setdefault(r["pair_id"], {})[r["side"]] = {"m": m, "masses": masses, "r": r_w2, "w_ok": w_ok}

    ma = np.array([by_p[p]["a"]["m"] for p in pair_ids], dtype=float)
    mb = np.array([by_p[p]["b"]["m"] for p in pair_ids], dtype=float)
    ra = np.array([by_p[p]["a"]["r"] for p in pair_ids], dtype=float)
    rb = np.array([by_p[p]["b"]["r"] for p in pair_ids], dtype=float)
    wa = np.array([by_p[p]["a"]["w_ok"] for p in pair_ids], dtype=float)
    wb = np.array([by_p[p]["b"]["w_ok"] for p in pair_ids], dtype=float)
    all_masses = [x for p in pair_ids for side in ("a", "b") for x in by_p[p][side]["masses"]]
    return {
        "ma": ma, "mb": mb, "delta": ma + mb,
        "ra": ra, "rb": rb, "rdelta": ra + rb,
        "wa": wa, "wb": wb,
        "med_mass": float(np.median(all_masses)),
    }


def _avg_pair_arrays(a1: dict, a2: dict) -> dict:
    return {
        "ma": 0.5 * (a1["ma"] + a2["ma"]),
        "mb": 0.5 * (a1["mb"] + a2["mb"]),
        "delta": 0.5 * (a1["delta"] + a2["delta"]),
        "ra": 0.5 * (a1["ra"] + a2["ra"]),
        "rb": 0.5 * (a1["rb"] + a2["rb"]),
        "rdelta": 0.5 * (a1["rdelta"] + a2["rdelta"]),
        "wa": 0.5 * (a1["wa"] + a2["wa"]),
        "wb": 0.5 * (a1["wb"] + a2["wb"]),
        "med_mass": 0.5 * (a1["med_mass"] + a2["med_mass"]),
    }


def pair_outcomes(arr: dict) -> dict:
    """4-way pair breakdown (in terms of passage-correct vs foil/real-world)."""
    ma, mb = arr["ma"], arr["mb"]
    n = len(ma)
    both_corr = int(np.sum((ma > 0) & (mb > 0)))
    both_wrong = int(np.sum((ma < 0) & (mb < 0)))
    a_only = int(np.sum((ma > 0) & (mb <= 0)))
    b_only = int(np.sum((ma <= 0) & (mb > 0)))
    return {
        "n": n,
        "both_corr": both_corr,
        "both_wrong": both_wrong,
        "a_only": a_only,
        "b_only": b_only,
        "both_corr_rate": both_corr / n,
        "both_wrong_rate": both_wrong / n,
        "const_rate": (a_only + b_only) / n,
        "neg_delta": int(np.sum(arr["delta"] < 0)),
        "neg_delta_rate": float(np.mean(arr["delta"] < 0)),
    }


def score_stream(res: dict, stream_name: str, pair_ids: list[str], clusters: list[str]) -> dict:
    arms = list(res["conds"].keys())
    arrays = {a: extract_pair_arrays(res, a, stream_name, pair_ids) for a in arms}
    clean = arrays["clean"]
    ctrl = arrays["rand_raw"]
    c2_mask = (clean["ma"] > 0) & (clean["mb"] > 0)
    n_c2 = int(c2_mask.sum())
    n_pairs = len(pair_ids)

    out = {"stream": stream_name, "n_pairs": n_pairs, "n_c2": n_c2, "arms": {}}
    for arm in arms:
        arr = arrays[arm]
        D = float(np.mean(arr["delta"] > 0))
        D_ctrl = float(np.mean(ctrl["delta"] > 0))
        d = (D - 0.5) / (D_ctrl - 0.5) if abs(D_ctrl - 0.5) > 1e-9 else float("nan")
        mean_delta = float(np.mean(arr["delta"]))
        mean_delta_ctrl = float(np.mean(ctrl["delta"]))
        s = mean_delta / mean_delta_ctrl if abs(mean_delta_ctrl) > 1e-9 else float("nan")
        PC_all = float(np.mean((arr["ma"] > 0) & (arr["mb"] > 0)))
        C = float(0.5 * (np.mean(arr["ma"] > 0) + np.mean(arr["mb"] > 0)))

        if n_c2 > 0:
            PC_c2 = float(np.mean((arr["ma"][c2_mask] > 0) & (arr["mb"][c2_mask] > 0)))
            PC_c2_ctrl = float(np.mean((ctrl["ma"][c2_mask] > 0) & (ctrl["mb"][c2_mask] > 0)))
            pc = (PC_c2 - 0.25) / (PC_c2_ctrl - 0.25) if abs(PC_c2_ctrl - 0.25) > 1e-9 else float("nan")
        else:
            PC_c2, pc = float("nan"), float("nan")

        has_w2 = not np.isnan(arr["rdelta"]).all()
        if has_w2:
            DR = float(np.mean(arr["rdelta"] > 0))
            sr = float(np.mean(arr["rdelta"]) / np.mean(ctrl["rdelta"])) if abs(np.mean(ctrl["rdelta"])) > 1e-9 else float("nan")
            w_acc = float(0.5 * (np.mean(arr["wa"]) + np.mean(arr["wb"])))
        else:
            DR, sr, w_acc = float("nan"), float("nan"), float("nan")

        # Bootstrap CIs for key metrics (only for lesioned arms vs ctrl, or raw for clean/ctrl)
        cis = {}
        if arm not in ("clean", "rand_raw"):
            cis["s"] = boot_wider(
                lambda idx, a_=arr, c_=ctrl: float(np.mean(a_["delta"][idx]) / np.mean(c_["delta"][idx])),
                n_pairs, clusters,
            )
            cis["d"] = boot_wider(
                lambda idx, a_=arr, c_=ctrl: float((np.mean(a_["delta"][idx] > 0) - 0.5) / max(1e-6, np.mean(c_["delta"][idx] > 0) - 0.5)),
                n_pairs, clusters,
            )
            if n_c2 > 0:
                c2_clusters = [clusters[i] for i in range(n_pairs) if c2_mask[i]]
                a_pc_c2 = ((arr["ma"][c2_mask] > 0) & (arr["mb"][c2_mask] > 0)).astype(float)
                c_pc_c2 = ((ctrl["ma"][c2_mask] > 0) & (ctrl["mb"][c2_mask] > 0)).astype(float)
                cis["pc"] = boot_wider(
                    lambda idx, ap=a_pc_c2, cp=c_pc_c2: float((np.mean(ap[idx]) - 0.25) / max(1e-6, np.mean(cp[idx]) - 0.25)),
                    n_c2, c2_clusters,
                )
        cis["PC_all"] = boot_wider(
            lambda idx, a_=arr: float(np.mean((a_["ma"][idx] > 0) & (a_["mb"][idx] > 0))),
            n_pairs, clusters,
        )
        cis["D"] = boot_wider(
            lambda idx, a_=arr: float(np.mean(a_["delta"][idx] > 0)),
            n_pairs, clusters,
        )
        cis["mean_delta"] = boot_wider(
            lambda idx, a_=arr: float(np.mean(a_["delta"][idx])),
            n_pairs, clusters,
        )

        # Outcomes on C2 subset too
        po_all = pair_outcomes(arr)
        po_c2 = pair_outcomes({k: v[c2_mask] if isinstance(v, np.ndarray) else v for k, v in arr.items()}) if n_c2 > 0 else None

        out["arms"][arm] = {
            "D": D, "d": d, "mean_delta": mean_delta, "s": s,
            "PC_all": PC_all, "PC_c2": PC_c2, "pc": pc, "C": C,
            "DR": DR, "sr": sr, "w_acc": w_acc, "med_mass": arr["med_mass"],
            "outcomes_all": po_all, "outcomes_c2": po_c2, "ci": cis,
        }
    return out


def paired_diff_analysis(res: dict, stream_a: str, stream_b: str, arm: str, pair_ids: list[str], clusters: list[str]) -> dict:
    """Paired comparison: stream_a minus stream_b under `arm`."""
    A = extract_pair_arrays(res, arm, stream_a, pair_ids)
    B = extract_pair_arrays(res, arm, stream_b, pair_ids)
    n = len(pair_ids)
    d_delta = A["delta"] - B["delta"]
    pc_a = ((A["ma"] > 0) & (A["mb"] > 0)).astype(float)
    pc_b = ((B["ma"] > 0) & (B["mb"] > 0)).astype(float)
    d_pc = pc_a - pc_b
    D_a = (A["delta"] > 0).astype(float)
    D_b = (B["delta"] > 0).astype(float)
    d_D = D_a - D_b
    return {
        "delta_diff": float(np.mean(d_delta)),
        "delta_diff_ci": boot_wider(lambda idx: float(np.mean(d_delta[idx])), n, clusters),
        "PC_diff": float(np.mean(d_pc)),
        "PC_diff_ci": boot_wider(lambda idx: float(np.mean(d_pc[idx])), n, clusters),
        "D_diff": float(np.mean(d_D)),
        "D_diff_ci": boot_wider(lambda idx: float(np.mean(d_D[idx])), n, clusters),
    }


def sentence_order_effect(res: dict, base: str, arm: str, pair_ids: list[str]) -> dict:
    """Compare first-mentioned vs second-mentioned sentence effect across bd and db orders."""
    bd = extract_pair_arrays(res, arm, f"{base}_bd", pair_ids)
    db = extract_pair_arrays(res, arm, f"{base}_db", pair_ids)
    # In bd: side a (born) is sentence 1, side b (died) is sentence 2.
    # In db: side b (died) is sentence 1, side a (born) is sentence 2.
    m_sent1 = np.concatenate([bd["ma"], db["mb"]])
    m_sent2 = np.concatenate([bd["mb"], db["ma"]])
    return {
        "m_sent1": float(np.mean(m_sent1)),
        "m_sent2": float(np.mean(m_sent2)),
        "sent2_minus_sent1": float(np.mean(m_sent2 - m_sent1)),
        "acc_sent1": float(np.mean(m_sent1 > 0)),
        "acc_sent2": float(np.mean(m_sent2 > 0)),
        "D_bd": float(np.mean(bd["delta"] > 0)),
        "D_db": float(np.mean(db["delta"] > 0)),
        "PC_bd": float(np.mean((bd["ma"] > 0) & (bd["mb"] > 0))),
        "PC_db": float(np.mean((db["ma"] > 0) & (db["mb"] > 0))),
    }


def format_report(res: dict, rows_doc: dict) -> tuple[str, dict]:
    pairs_by_id = {p["pair_id"]: p for p in rows_doc["pairs"]}
    # Unique pair_ids in exact order
    seen = set()
    pair_ids = []
    for r in res["rows_meta"]["no_passage"]:
        if r["pair_id"] not in seen:
            seen.add(r["pair_id"])
            pair_ids.append(r["pair_id"])
    clusters = [pairs_by_id[p]["b"]["answer"] for p in pair_ids]

    streams_eval = ["no_passage", "true_avg", "swap_avg", "true_bd", "true_db", "swap_bd", "swap_db"]
    scored = {s: score_stream(res, s, pair_ids, clusters) for s in streams_eval}

    lines = []
    lines.append(f"=== Run 61 Tiny-Story Passage Test: {res['model_key']} (lens={res['lens_kind']}, band={res['band']}, n_pairs={len(pair_ids)}) ===")
    lines.append(f"Wall: {res.get('wall_s', 0)/60:.2f} min | Est USD: ${res.get('usd_est', 0):.2f} | Errors: {res.get('errors') or 'none'}")
    lines.append("")

    for s in ("no_passage", "true_avg", "swap_avg"):
        sc = scored[s]
        lines.append(f"--- Stream: {s} (n_pairs={sc['n_pairs']}, clean C2={sc['n_c2']}/{sc['n_pairs']}) ---")
        lines.append(f"{'arm':10s} {'D':>6s} {'d':>6s} {'meanΔ':>7s} {'s [95% CI]':>24s} {'PC_all':>7s} {'PC_C2':>7s} {'pc [95% CI]':>24s} {'C':>6s} {'DR':>6s} {'mass':>6s}")
        for arm, m in sc["arms"].items():
            s_str = f"{m['s']:.3f} [{m['ci']['s'][0]:.2f},{m['ci']['s'][1]:.2f}]" if "s" in m["ci"] else f"{m['s']:.3f}" if np.isfinite(m["s"]) else "  -   "
            pc_str = f"{m['pc']:.3f} [{m['ci']['pc'][0]:.2f},{m['ci']['pc'][1]:.2f}]" if "pc" in m["ci"] else f"{m['pc']:.3f}" if np.isfinite(m["pc"]) else "  -   "
            dr_str = f"{m['DR']:.3f}" if np.isfinite(m["DR"]) else "  -  "
            lines.append(
                f"{arm:10s} {m['D']:6.3f} {m['d']:6.3f} {m['mean_delta']:+7.2f} {s_str:>24s} "
                f"{m['PC_all']:7.3f} {m['PC_c2']:7.3f} {pc_str:>24s} {m['C']:6.3f} {dr_str:>6s} {m['med_mass']:6.3f}"
            )
        lines.append("")

    lines.append("--- 4-Way Pair Outcomes on swap_avg (passage-correct vs real-world) vs true_avg & no_passage ---")
    lines.append(f"{'stream':11s} {'arm':10s} {'both_pass':>10s} {'both_RW':>9s} {'const_1c':>10s} {'Δ<0 (RW>P)':>11s} {'C_pass':>7s}")
    for s in ("no_passage", "true_avg", "swap_avg"):
        for arm in ("clean", "rand_raw", "L0mean", "L0zero", "L0meanBS", "L0zeroBS"):
            if arm not in scored[s]["arms"]:
                continue
            m = scored[s]["arms"][arm]
            po = m["outcomes_all"]
            lines.append(
                f"{s:11s} {arm:10s} {po['both_corr']:3d} ({po['both_corr_rate']*100:4.1f}%) "
                f"{po['both_wrong']:2d} ({po['both_wrong_rate']*100:4.1f}%) "
                f"{po['a_only']+po['b_only']:2d} ({po['const_rate']*100:4.1f}%) "
                f"{po['neg_delta']:2d} ({po['neg_delta_rate']*100:4.1f}%) {m['C']:7.3f}"
            )
    lines.append("")

    # Paired diffs
    diffs = {}
    lines.append("--- Paired Contrasts (95% wider bootstrap CI) ---")
    for label, sa, sb in [("H1: true_avg - no_passage", "true_avg", "no_passage"),
                          ("H2: swap_avg - true_avg", "swap_avg", "true_avg"),
                          ("swap_avg - no_passage", "swap_avg", "no_passage")]:
        diffs[label] = {}
        lines.append(f"  {label}:")
        for arm in ("clean", "rand_raw", "L0mean", "L0zero", "L0meanBS", "L0zeroBS"):
            if arm not in res["conds"]:
                continue
            df = paired_diff_analysis(res, sa, sb, arm, pair_ids, clusters)
            diffs[label][arm] = df
            lines.append(
                f"    {arm:9s}: Δdiff={df['delta_diff']:+6.2f} [{df['delta_diff_ci'][0]:+5.2f},{df['delta_diff_ci'][1]:+5.2f}] | "
                f"PC_diff={df['PC_diff']:+6.3f} [{df['PC_diff_ci'][0]:+6.3f},{df['PC_diff_ci'][1]:+6.3f}] | "
                f"D_diff={df['D_diff']:+6.3f} [{df['D_diff_ci'][0]:+6.3f},{df['D_diff_ci'][1]:+6.3f}]"
            )
    lines.append("")

    # Sentence order balance
    order_eff = {}
    lines.append("--- Sentence-Order Counterbalance Check (bd vs db; sent2 - sent1 recency) ---")
    for base in ("true", "swap"):
        order_eff[base] = {}
        for arm in ("clean", "rand_raw", "L0mean", "L0zero"):
            if arm not in res["conds"]:
                continue
            oe = sentence_order_effect(res, base, arm, pair_ids)
            order_eff[base][arm] = oe
            lines.append(
                f"  {base:4s} {arm:8s}: D_bd={oe['D_bd']:.3f} D_db={oe['D_db']:.3f} | PC_bd={oe['PC_bd']:.3f} PC_db={oe['PC_db']:.3f} | "
                f"m_s1={oe['m_sent1']:+.2f} m_s2={oe['m_sent2']:+.2f} (s2-s1={oe['sent2_minus_sent1']:+.2f})"
            )
    lines.append("")

    # Real-world clean strength correlation with swap_avg degradation
    corr_out = {}
    no_clean = extract_pair_arrays(res, "clean", "no_passage", pair_ids)
    lines.append("--- Correlation: Clean Real-World Margin (Δ_no_clean) vs Swapped-Passage Margin (Δ_swap) ---")
    for arm in ("clean", "rand_raw", "L0mean", "L0zero", "L0meanBS", "L0zeroBS"):
        if arm not in res["conds"]:
            continue
        sw = extract_pair_arrays(res, arm, "swap_avg", pair_ids)
        tr = extract_pair_arrays(res, arm, "true_avg", pair_ids)
        r_sw = float(np.corrcoef(no_clean["delta"], sw["delta"])[0, 1])
        r_tr = float(np.corrcoef(no_clean["delta"], tr["delta"])[0, 1])
        corr_out[arm] = {"r_swap": r_sw, "r_true": r_tr}
        lines.append(f"  {arm:9s}: corr(Δ_no_clean, Δ_swap) = {r_sw:+.3f} | corr(Δ_no_clean, Δ_true) = {r_tr:+.3f}")

    summary = {"scored": scored, "diffs": diffs, "order_effect": order_eff, "rw_corr": corr_out}
    return "\n".join(lines), summary


def main(argv: list[str]) -> None:
    if not argv:
        raise SystemExit("Usage: python3 run61_stories_analyze.py <results.json>")
    res_path = Path(argv[0])
    res = json.loads(res_path.read_text())
    rows_doc = json.loads((Path(__file__).resolve().parent / "data" / "run57_rows_v1.json").read_text())
    txt, summ = format_report(res, rows_doc)
    print(txt)
    out_txt = res_path.with_suffix(".summary.txt")
    out_json = res_path.with_suffix(".summary.json")
    out_txt.write_text(txt + "\n")
    out_json.write_text(json.dumps(summ, indent=2))
    print(f"\nWrote {out_txt} and {out_json}")


if __name__ == "__main__":
    main(sys.argv[1:])
