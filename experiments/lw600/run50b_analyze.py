"""lw600 Run 50b analysis (LW600_prereg_run50b.md; Run 50's measures, floors, labels and readings from LW600_prereg_run50.md, unchanged).
Stdlib + numpy; runs on the device with /usr/bin/python3:

    /usr/bin/python3 experiments/lw600/run50b_analyze.py

Reuses run50_analyze.py (imported, not modified) for aggregation, floors, labels (FORMAT included), the RAPM bootstrap, Run 49's N and
Readings 1 to 5; adds choice accuracy (the share of WCST / RAPM multiple-choice turns whose largest option-digit logit is the right option)
beside the suite's score, Run 50b's mechanical checks (anchors, rendering without the opening tag, forced = free on the first eight WCST
trials of game 0, the suite's hashes), per-game values and the first twelve WCST turns of game 0 for INTACT, HEAVY and LATE.
Reads results/lw600/run50b_parts/ (smoke_r50b.json, run_r50b_c*.json); writes results/lw600/run50b_summary.txt and .json.
"""
from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run50_analyze as AN  # noqa: E402

WS = AN.WS
PARTS = WS / "results" / "lw600" / "run50b_parts"
ARMS, TESTS = AN.ARMS, AN.TESTS


def add_choice(A: dict, games: list) -> None:
    for arm, tt in A.items():
        for test in ("wcst", "rapm_mc"):
            r = tt.get(test)
            if not r:
                continue
            ms = [g["metrics"] for g in games if g["arm"] == arm and g["test"] == test and g["status"] == "done"]
            n = sum(m.get("choice_n", 0) for m in ms)
            r["choice_accuracy"] = sum(m.get("choice_correct", 0) for m in ms) / n if n else None
            r["choice_per_game"] = [m.get("choice_accuracy") for m in ms]
            r["greedy_is_option_rate"] = sum(m.get("greedy_is_digit", 0) for m in ms) / n if n else None


def mechanical(smoke, prods: list, run44, zh: dict) -> dict:
    base = AN.mechanical(smoke, prods, run44, zh, {})
    mc = {k: base[k] for k in ("anchors", "render", "hashes", "no_crash")}
    eq = (smoke or {}).get("equality")
    mc["forced_equals_free"] = {"pass": bool(eq and eq.get("pass")), "free": (eq or {}).get("free"), "forced": (eq or {}).get("forced"),
                                "same_cards": (eq or {}).get("same_cards")}
    mc["intact_eos"] = dict(base["intact_eos"], info_only=True)  # Run 50's check, not one of Run 50b's (the forced reply always closes)
    mc["all_pass"] = all(v["pass"] for k, v in mc.items() if isinstance(v, dict) and "pass" in v and k != "intact_eos")
    return mc


def summarize(smoke, prods, run44, zh, N_info, spend=None) -> dict:
    S = AN.summarize(smoke, prods, run44, zh, N_info, spend)
    games = [g for p in prods for g in p["games"]]
    add_choice(S["aggregate"], games)
    S["mechanical"] = mechanical(smoke, prods, run44, zh)
    S["choice"] = {arm: {t: (S["aggregate"].get(arm, {}).get(t) or {}).get("choice_accuracy") for t in ("wcst", "rapm_mc")} for arm in ARMS}
    return S


def render(S: dict) -> str:
    txt = AN.render(S).replace("LW600 Run 50:", "LW600 Run 50b (forced-choice answers):", 1)
    lines = txt.splitlines()
    mc = S["mechanical"]
    out = []
    for ln in lines:
        if ln.startswith("MECHANICAL CHECKS"):
            out.append(f"MECHANICAL CHECKS (Run 50b): {'all pass' if mc['all_pass'] else 'FAILED'}")
            fe = mc["forced_equals_free"]
            out.append(f"  forced choice equals free answering, first eight WCST trials of game 0 (INTACT): {'pass' if fe['pass'] else 'FAIL'} "
                       f"free {fe['free']} forced {fe['forced']} same cards {fe['same_cards']}")
            continue
        if ln.startswith("  INTACT replies end before the limit"):
            out.append(ln.replace("  INTACT replies end before the limit:", "  (information, Run 50's check, not Run 50b's) INTACT replies end by themselves:"))
            continue
        out.append(ln)
    out.append("")
    out.append("CHOICE ACCURACY (largest option-digit logit is the right option) beside the suite's score (greedy token)")
    for arm in ARMS:
        a = S["aggregate"].get(arm)
        if not a:
            continue
        for t in ("wcst", "rapm_mc"):
            r = a.get(t)
            if r:
                out.append(f"  {arm:10s} {t:8s} suite accuracy {AN._f(r.get('accuracy'))}, choice accuracy {AN._f(r.get('choice_accuracy'))} "
                           f"(per game {[AN._f(x) for x in r.get('choice_per_game') or []]}), greedy token is an option digit {AN._f(r.get('greedy_is_option_rate'))}")
    return "\n".join(out) + "\n"


def main() -> None:
    smoke_p = PARTS / "smoke_r50b.json"
    smoke = json.loads(smoke_p.read_text()) if smoke_p.exists() else None
    prods = [json.loads(Path(p).read_text()) for p in sorted(glob.glob(str(PARTS / "run_r50b_c*.json"))) if not p.endswith("_partial.json")]
    if not prods:
        raise SystemExit(f"no production results in {PARTS}")
    r44p = WS / "results" / "lw600" / "run44_parts" / "qwen27_run.json"
    run44 = json.loads(r44p.read_text()) if r44p.exists() else None
    zh = AN.zip_hashes(WS / "references" / "cognitiveeval_deb6ff9" / "cognitiveeval_src.zip")
    N_info = AN.run49_N(WS / "results" / "lw600" / "run49_summary.json")
    sp = WS / "results" / "lw600" / "run50b_spend.json"
    spend = json.loads(sp.read_text()) if sp.exists() else None
    S = summarize(smoke, prods, run44, zh, N_info, spend)
    txt = render(S)
    (WS / "results" / "lw600" / "run50b_summary.txt").write_text(txt)
    (WS / "results" / "lw600" / "run50b_summary.json").write_text(json.dumps(S, indent=1, default=str))
    print(txt)


if __name__ == "__main__":
    main()
