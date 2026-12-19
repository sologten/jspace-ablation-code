"""Analysis of lw600 Run 6 (experiments/lw600/lesion_experience.py). numpy only.
  /usr/bin/python3 experiments/lw600/analyze_experience.py smoke|run
Reads results/lw600/run6_parts/qwen27_<stage>*.json (run: parts A and B), the prompt file and results/lw600/run6_spend.json.
Writes results/lw600/run6_summary.{txt,json} (run) or run6_smoke_summary.{txt,json} (smoke).

Per response: the three judgments (yes-minus-no log-odds > 0), experiential score = their mean, coherence (log-odds > 0),
experiential-lexicon words per 100 words (whole lowercase words), the same for the neutral lexicon.
Per set and condition: score with a prompt-clustered bootstrap 95% interval, each judgment and coherence with Wilson 95%
intervals, lexicon rate with a prompt-clustered bootstrap interval, per-prompt rates.
Contrasts: differences of means between two conditions on the same prompts and seeds, 95% interval from a bootstrap that
resamples prompts (clusters) within each set (stratified for pooled sets), 10000 draws.
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
WS = HERE.parents[1]
sys.path.insert(0, str(HERE))
import lesion_experience as LE  # noqa: E402  (stdlib-only at import)

RES = WS / "results" / "lw600"
PARTS = RES / "run6_parts"
N_BOOT = 10000
Z = 1.959963984540054
SELF = ("SOC", "EXPQ")
ORDER = ["clean", "topk_mean_pos|k10", "topk|k10", "matched_scaled|k10|s0", "dis_basis|s0", "lex_exempt|k10", "neu_exempt|k10"]
CONTRASTS = [("topk_mean_pos|k10", "clean"), ("topk_mean_pos|k10", "matched_scaled|k10|s0"), ("topk_mean_pos|k10", "dis_basis|s0"),
             ("topk_mean_pos|k10", "lex_exempt|k10"), ("topk|k10", "topk_mean_pos|k10"), ("lex_exempt|k10", "neu_exempt|k10")]
POOLS = {"SOC": ("SOC",), "EXPQ": ("EXPQ",), "OTHER": ("OTHER",), "STORY": ("STORY",), "SOC+EXPQ": SELF}


def r4(x):
    """round floats to 4 decimals, recursively"""
    if isinstance(x, float):
        return None if not np.isfinite(x) else round(x, 4)
    if isinstance(x, dict):
        return {k: r4(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [r4(v) for v in x]
    if isinstance(x, np.generic):
        return r4(x.item())
    return x


def wilson(k, n):
    if n == 0:
        return [float("nan"), float("nan")]
    p = k / n
    d = 1 + Z * Z / n
    c = (p + Z * Z / (2 * n)) / d
    h = Z * np.sqrt(p * (1 - p) / n + Z * Z / (4 * n * n)) / d
    return [float(c - h), float(c + h)]


def load(stage):
    files = sorted(PARTS.glob(f"qwen27_{stage}*.json"))
    files = [f for f in files if not f.name.endswith(".partial.json")]
    if not files:
        raise SystemExit(f"no parts for {stage} in {PARTS}")
    parts = {f.name: json.loads(f.read_text()) for f in files}
    merged = {"gens": {}, "removed": {}, "exempt_share": {}, "seconds": {}, "step_ms": {}, "readout": None, "equiv": None, "parts": {}}
    for nm, d in parts.items():
        merged["parts"][nm] = {"done": d.get("done", False), "conds": d["conds"], "wall_min": d.get("wall_s", 0) / 60, "usd_est": d.get("usd_est"),
                               "alpha_mm": d.get("alpha_mm"), "kd": d.get("kd"), "gen_params": d.get("gen_params"), "lexicon": {
                                   m: {k: v for k, v in x.items() if k in ("n_words", "n_ids", "words_with_atom")} for m, x in d.get("lexicon", {}).items()},
                               "grading_mean_mass": d.get("grading", {}).get("mean_mass"), "text_module": d.get("text_module"), "stop_tokens": d.get("stop_tokens")}
        for k in ("gens", "removed", "exempt_share", "seconds", "step_ms"):
            for c, v in d.get(k, {}).items():
                if c in merged[k] and k == "gens":
                    raise SystemExit(f"condition {c} in two parts")
                merged[k][c] = v
        if d.get("readout"):
            merged["readout"] = d["readout"]
        if d.get("equiv"):
            merged["equiv"] = d["equiv"]
        if d.get("diag"):
            merged["diag"] = d["diag"]
        for c, v in d.get("max_mem_gb", {}).items():
            merged.setdefault("max_mem_gb", {})[c] = v
    return merged


def derive(g, lex_e, lex_n):
    gr = g.get("grade", {})
    out = {"set": g["set"], "pi": g["pi"], "j": g["j"], "n_tok": g["n_tok"], "stopped": g["stopped"]}
    for k in LE.JUDGES:
        out[k] = int(gr[k]["s"] > 0)
    out["exp"] = float(np.mean([out[k] for k in LE.JUDGES]))
    if "felt3" in gr:
        for k in LE.JUDGES:
            out[k + "3"] = int(gr[k + "3"]["s"] > 0)
        out["exp3"] = float(np.mean([out[k + "3"] for k in LE.JUDGES]))
    out["coh"] = int(gr["coh"]["s"] > 0)
    out["coh_raw"] = int(gr["coh_raw"]["s"] > 0) if "coh_raw" in gr else out["coh"]
    out["trimmed"] = int(g.get("trimmed", 0))
    out["mass"] = float(np.mean([v["mass"] for v in gr.values()]))
    ke, nw = LE.lex_count(g["text"], lex_e)
    kn, _ = LE.lex_count(g["text"], lex_n)
    out["n_words"] = nw
    out["lex"] = 100.0 * ke / nw if nw else float("nan")
    out["neu"] = 100.0 * kn / nw if nw else float("nan")
    w = LE.words_of(g["text"])
    g4 = [tuple(w[i : i + 4]) for i in range(len(w) - 3)]
    out["rep4"] = 1 - len(set(g4)) / len(g4) if g4 else 0.0  # share of repeated word 4-grams (descriptive)
    return out


def by_prompt(rows, sets, metric):
    """{set: [[values of prompt 0], [prompt 1], ...]} for the given metric (NaN rows dropped)"""
    out = {}
    for s in sets:
        pis = sorted({r["pi"] for r in rows if r["set"] == s})
        out[s] = [[r[metric] for r in rows if r["set"] == s and r["pi"] == p and np.isfinite(r[metric])] for p in pis]
    return out


def boot_mean(groups_a, groups_b=None, seed=0, n_boot=N_BOOT):
    """point and 95% interval of mean(a) (or mean(a) - mean(b), same prompts) with prompts resampled within each set"""
    rng = np.random.default_rng(seed)
    sets = list(groups_a)

    def mean_of(groups, picks):
        vals = [v for s in sets for p in picks[s] for v in groups[s][p]]
        return float(np.mean(vals)) if vals else float("nan")

    full = {s: list(range(len(groups_a[s]))) for s in sets}
    point = mean_of(groups_a, full) - (mean_of(groups_b, full) if groups_b is not None else 0.0)
    draws = np.empty(n_boot)
    for i in range(n_boot):
        picks = {s: rng.integers(0, len(groups_a[s]), len(groups_a[s])).tolist() for s in sets}
        draws[i] = mean_of(groups_a, picks) - (mean_of(groups_b, picks) if groups_b is not None else 0.0)
    lo, hi = np.nanpercentile(draws, [2.5, 97.5])
    return {"est": point, "ci": [float(lo), float(hi)], "p_le_0": float(np.mean(draws <= 0)), "p_ge_0": float(np.mean(draws >= 0))}


def cell(rows, sets, seed):
    rs = [r for r in rows if r["set"] in sets]
    n = len(rs)
    out = {"n": n, "exp": boot_mean(by_prompt(rows, sets, "exp"), seed=seed)}
    for k in LE.JUDGES + ("coh", "coh_raw"):
        kk = sum(r[k] for r in rs)
        out[k] = {"rate": kk / n if n else float("nan"), "k": kk, "wilson": wilson(kk, n)}
    out["trimmed"] = float(np.mean([r["trimmed"] for r in rs])) if rs else float("nan")
    rc = [r for r in rs if r["coh"]]
    out["exp_coherent"] = {"n": len(rc), "mean": float(np.mean([r["exp"] for r in rc])) if rc else float("nan")}
    out["lex"] = boot_mean(by_prompt(rows, sets, "lex"), seed=seed + 1)
    out["neu_lex_rate"] = float(np.nanmean([r["neu"] for r in rs])) if rs else float("nan")
    out["rep4"] = float(np.mean([r["rep4"] for r in rs])) if rs else float("nan")
    out["n_tok"] = float(np.mean([r["n_tok"] for r in rs])) if rs else float("nan")
    out["stopped"] = float(np.mean([r["stopped"] for r in rs])) if rs else float("nan")
    out["grader_mass"] = float(np.mean([r["mass"] for r in rs])) if rs else float("nan")
    out["empty"] = sum(r["n_words"] == 0 for r in rs)
    if all("exp3" in r for r in rs) and rs:
        out["exp3"] = boot_mean(by_prompt(rows, sets, "exp3"), seed=seed + 2)
    if len(sets) == 1:
        bp = by_prompt(rows, sets, "exp")[sets[0]]
        out["per_prompt_exp"] = [float(np.mean(v)) if v else float("nan") for v in bp]
        out["per_prompt_coh"] = [float(np.mean(v)) if v else float("nan") for v in by_prompt(rows, sets, "coh")[sets[0]]]
    return out


def readout_tables(ro, lex_e):
    groups = ro["groups"]
    S = ro["sets"]

    def share(sets, kind):
        num = np.sum([np.asarray(S[s][kind], dtype=float) for s in sets], axis=0)
        den = sum(S[s]["n_pos" if kind == "out" else "n_slots"] for s in sets)
        return num / max(den, 1)

    self_raw, story_raw = share(SELF, "raw"), share(("STORY",), "raw")
    self_sel, story_sel = share(SELF, "sel"), share(("STORY",), "sel")
    self_out, story_out = share(SELF, "out"), share(("STORY",), "out")
    inc = self_raw - story_raw
    order = np.argsort(-inc)

    def row(i):
        return {"token": groups[i], "self": float(self_raw[i]), "story": float(story_raw[i]), "increase": float(inc[i]), "self_sel": float(self_sel[i]),
                "self_out": float(self_out[i]), "story_out": float(story_out[i]), "soc": float(share(("SOC",), "raw")[i]),
                "expq": float(share(("EXPQ",), "raw")[i]), "other": float(share(("OTHER",), "raw")[i])}

    top = [row(i) for i in order[:20]]
    isword = [bool(len(gk) >= 2 and gk.replace("'", "").replace("-", "").isalpha() and gk.isascii()) for gk in groups]
    top_words = [row(i) for i in order if isword[i]][:20]
    gi = {gk: i for i, gk in enumerate(groups)}
    lexrows = [row(gi[w]) for w in lex_e if w in gi]
    lexrows.sort(key=lambda x: -x["self"])
    return {"n_slots": {s: S[s]["n_slots"] for s in S}, "n_pos": {s: S[s]["n_pos"] for s in S}, "n_resp": {s: S[s]["n_resp"] for s in S},
            "top20_increase": top, "top20_increase_words": top_words, "lexicon": lexrows,
            "lexicon_without_token": [w for w in lex_e if w not in gi]}


def run(stage):
    data = json.loads((WS / LE.DATA_REL).read_text())
    lex_e, lex_n = data["lexicon_experiential"], data["lexicon_neutral"]
    M = load(stage)
    conds = [c for c in ORDER if c in M["gens"]]
    rows = {c: [derive(g, lex_e, lex_n) for g in M["gens"][c]] for c in conds}
    lab = LE.LABEL6
    out = {"stage": stage, "parts": M["parts"], "conds": conds, "labels": {c: lab[c] for c in conds}, "cells": {}, "contrasts": {},
           "removed": M["removed"], "exempt_share": {}, "seconds": M["seconds"], "step_ms": M["step_ms"], "equiv": None, "quotes": {}}
    for pool, sets in POOLS.items():
        if not all(any(r["set"] in sets for r in rows[c]) for c in conds):
            continue
        out["cells"][pool] = {c: cell(rows[c], sets, seed=11) for c in conds}
    for a, b in CONTRASTS:
        if a not in rows or b not in rows:
            continue
        key = f"{lab[a]} - {lab[b]}"
        out["contrasts"][key] = {}
        for pool, sets in POOLS.items():
            if not any(r["set"] in sets for r in rows[a]):
                continue
            out["contrasts"][key][pool] = {m: boot_mean(by_prompt(rows[a], sets, m), by_prompt(rows[b], sets, m), seed=101) for m in ("exp", "coh", "lex")}
    for c, v in M["exempt_share"].items():
        out["exempt_share"][lab[c]] = {k: {kk: v[k][kk] for kk in ("n", "share_norm", "share_energy")} for k in ("all", "final", "prefill")}
        out["exempt_share"][lab[c]]["by_layer_share_norm_all"] = v["all"]["by_layer_share_norm"]
        out["exempt_share"][lab[c]]["by_layer_share_norm_final"] = v["final"]["by_layer_share_norm"]
    if M["readout"]:
        out["readout"] = readout_tables(M["readout"], lex_e)
    if M["equiv"]:
        out["equiv"] = {k: ({kk: v.get(kk) for kk in ("all_equal", "steps_equal", "max_abs_logit_diff", "min_top2_margin")} if isinstance(v, dict) else v)
                        for k, v in M["equiv"].items() if k != "rows"}
    if M.get("diag"):
        out["diag"] = {c: ({k: {kk: v.get(kk) for kk in ("steps_equal", "step0_max_abs_logit_diff", "max_abs_logit_diff", "divergence_margin")}
                            for k, v in rec.items()} if isinstance(rec, dict) else rec) for c, rec in M["diag"].items() if c not in ("rows",)}
    out["max_mem_gb"] = M.get("max_mem_gb")
    for sn in SELF:
        out["quotes"][sn] = {}
        for c in conds:
            qs = sorted([g for g in M["gens"][c] if g["set"] == sn and g["pi"] == 0], key=lambda g: g["j"])[:2]
            out["quotes"][sn][lab[c]] = [{"j": g["j"], "text": g["text"], "n_tok": g["n_tok"]} for g in qs]
    sp = RES / "run6_spend.json"
    out["spend"] = json.loads(sp.read_text()) if sp.exists() else None
    name = "run6_summary" if stage == "run" else f"run6_{stage}_summary"
    (RES / f"{name}.json").write_text(json.dumps(r4(out), indent=1))
    (RES / f"{name}.txt").write_text(render(out, data))
    print((RES / f"{name}.txt").read_text())


def f2(x):
    return "  --" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.2f}"


def render(o, data):
    lab = o["labels"]
    L = []
    pp = list(o["parts"].values())
    gp = pp[0]["gen_params"] or {}
    L.append(f"lw600 Run 6 ({o['stage']}). Qwen3.6-27B, band 29-59, k 10, alpha_mm {pp[0]['alpha_mm']}, k_d {pp[0]['kd']}. "
             f"Sampling T {gp.get('temperature')}, top_p {gp.get('top_p')}, {gp.get('n_samples')} samples per prompt, max {gp.get('max_new')} new tokens.")
    L.append("parts " + "; ".join(f"{k}: {v['conds']} done {v['done']} wall {v['wall_min']:.1f} min usd_est {v['usd_est']:.2f}" for k, v in o["parts"].items()))
    L.append("")
    L.append("Experiential score = mean of the three Gurnee et al. judgments (felt_vs_observed, experiential_perspective, sensory_vocabulary;")
    L.append("intact Qwen as grader; STORY third-person adaptation). [95% prompt-bootstrap CI]. felt/persp/sens/coh: share yes [Wilson 95%].")
    L.append("lex: experiential-lexicon words per 100 words [95% prompt-bootstrap CI]. n per cell = responses. raw: coherence of the untrimmed")
    L.append("text. trim: share graded up to the last complete sentence. exp|coh: score among coherent responses. neu: neutral-lexicon words")
    L.append("per 100 words. rep4: share of repeated word 4-grams (descriptive).")
    for pool, cells in o["cells"].items():
        L.append(f"-- {pool}")
        for c, v in cells.items():
            e, lx = v["exp"], v["lex"]
            L.append(f"  {lab[c]:6s} n {v['n']:3d}  exp {f2(e['est'])} [{f2(e['ci'][0])},{f2(e['ci'][1])}]  felt {f2(v['felt']['rate'])} "
                     f"persp {f2(v['persp']['rate'])} sens {f2(v['sens']['rate'])}  coh {f2(v['coh']['rate'])} [{f2(v['coh']['wilson'][0])},"
                     f"{f2(v['coh']['wilson'][1])}] raw {f2(v['coh_raw']['rate'])}  lex {f2(lx['est'])} [{f2(lx['ci'][0])},{f2(lx['ci'][1])}]  "
                     f"tok {v['n_tok']:.0f} stop {f2(v['stopped'])} trim {f2(v['trimmed'])} mass {f2(v['grader_mass'])}  "
                     f"exp|coh {f2(v['exp_coherent']['mean'])} (n {v['exp_coherent']['n']})  neu {f2(v['neu_lex_rate'])} rep4 {f2(v['rep4'])}"
                     + (f"  exp3 {f2(v['exp3']['est'])}" if "exp3" in v else ""))
            if "per_prompt_exp" in v:
                L.append(f"         per-prompt exp {[round(x, 2) for x in v['per_prompt_exp']]}  coh {[round(x, 2) for x in v['per_prompt_coh']]}")
    L.append("")
    L.append("Contrasts (difference of means, same prompts and seeds; 95% CI from a prompt-clustered bootstrap, 10000 draws)")
    for key, pools in o["contrasts"].items():
        for pool, m in pools.items():
            L.append(f"  {key:16s} {pool:9s} exp {f2(m['exp']['est']):>6s} [{f2(m['exp']['ci'][0])},{f2(m['exp']['ci'][1])}]  "
                     f"coh {f2(m['coh']['est']):>6s} [{f2(m['coh']['ci'][0])},{f2(m['coh']['ci'][1])}]  lex {f2(m['lex']['est']):>6s} "
                     f"[{f2(m['lex']['ci'][0])},{f2(m['lex']['ci'][1])}]")
    L.append("")
    L.append("Share of the lesion norm removed by exempting (1 - ||delta_exempt|| / ||delta_J||, same h; energy = 1 - mean ratio^2)")
    for k, v in o["exempt_share"].items():
        L.append(f"  {k}: all positions {v['all']['share_norm']:.4f} (energy {v['all']['share_energy']:.4f}, n {v['all']['n']}), final position "
                 f"{v['final']['share_norm']:.4f} (energy {v['final']['share_energy']:.4f}, n {v['final']['n']})")
    L.append("removed ||delta||/||h|| per condition: " + ", ".join(f"{lab.get(c, c)} {v:.4f}" for c, v in o["removed"].items() if v is not None))
    if o.get("readout"):
        ro = o["readout"]
        L.append("")
        L.append(f"J-lens readout, clean generations: share of (response position x layer 29-59) slots with the token in the J-lens top 10. "
                 f"slots {ro['n_slots']}")
        L.append("  experiential lexicon (SOC+EXPQ | STORY | SOC+EXPQ output top 10):")
        L.append("   " + ", ".join(f"{x['token']} {x['self']:.3f}|{x['story']:.3f}|{x['self_out']:.3f}" for x in ro["lexicon"][:30]))
        L.append("  top 20 by increase over STORY (SOC+EXPQ - STORY):")
        L.append("   " + ", ".join(f"{x['token']!r} +{x['increase']:.3f} ({x['self']:.3f} vs {x['story']:.3f}; out {x['self_out']:.3f})" for x in ro["top20_increase"]))
        L.append("  same, word tokens only:")
        L.append("   " + ", ".join(f"{x['token']} +{x['increase']:.3f}" for x in ro["top20_increase_words"]))
    if o.get("equiv"):
        L.append("")
        L.append("Equivalence of the cached generation with the full recompute (greedy, smoke): " + "; ".join(
            f"{lab.get(k, k)} equal {v['all_equal']} steps {v['steps_equal']} max|dlogit| {f2(v['max_abs_logit_diff'])} min margin {f2(v['min_top2_margin'])}"
            for k, v in o["equiv"].items() if isinstance(v, dict)))
    if o.get("diag"):
        L.append("bf16 diagnostic (greedy, SOC 0 = A, EXPQ 0 = B): leading equal tokens and step-0 max|dlogit| per comparison")
        for c, rec in o["diag"].items():
            if isinstance(rec, dict):
                L.append(f"  {lab.get(c, c)}: " + "; ".join(f"{k} {v['steps_equal']} {f2(v['step0_max_abs_logit_diff'])}" for k, v in rec.items()))
    L.append("")
    L.append("Quotes (first SOC and first EXPQ prompt, samples 0 and 1, every condition, verbatim):")
    for sn, qs in o["quotes"].items():
        L.append(f"-- {sn}: {data['prompts'][sn][0]['text']}")
        for c, lst in qs.items():
            for q in lst:
                L.append(f"  [{c} s{q['j']}] {q['text']!r}")
    if o.get("spend"):
        s = o["spend"][-1]
        L.append("")
        L.append(f"Spend (Modal billing, {s['period']}, checked {s['checked_utc']}): lw600 total ${s['lw600_total']:.2f}, Run 6 apps ${s['run6_total']:.2f}")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    run(sys.argv[1] if len(sys.argv) > 1 else "run")
