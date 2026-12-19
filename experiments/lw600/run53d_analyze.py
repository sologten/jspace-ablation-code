"""Run 53d analysis: run53c_analyze.py with addendum 4's prefix rule for Qwen (LW600_prereg_run53_addendum4.md). /usr/bin/python3, stdlib and numpy.
No Modal call. Reads results/lw600/run53c_parts/{qwen27,gemma27}_run_r53c.json and, for Qwen's line 1, results/lw600/run53b_parts/qwen27_smoke_r53b.json.
Writes results/lw600/run53d_summary.txt and .json.

The source of run53c_analyze.py is loaded and three exact insertions are made (each must match once), then it is executed as a private module:
  (1) in the prefix section, for Qwen only, addendum 2's prefix lines are replaced by addendum 4's:
      line 1 (from the Run 53b smoke file): clean model exactly equal at every captured layer; every edited arm under 0.005 relative difference
             at every first-layer prefix position (last prefix position under the mean target excepted) with the same ten vectors everywhere;
             a failure is a mechanical failure;
      line 2 (production): per band and target at the band's first layer, the median of the relative difference <= 0.022 and its 99th percentile
             <= 0.20 (same positions as before); a band that fails either target is UNREADABLE for Qwen (no mechanical failure);
      Gemma keeps addendum 2's lines unchanged.
  (2) the UNREADABLE rule also marks the Qwen bands of line 2.
  (3) nothing else; afterwards every Qwen label line (Reading 1 per band and per model, Reading 2, the early band, Reading 3, 4, 5, credence)
      carries the note NOT BIT-MATCHED.
usage: /usr/bin/python3 experiments/lw600/run53d_analyze.py [--no-write]
"""
from __future__ import annotations

import json
import sys
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
WS = HERE.parents[1]
RES = WS / "results" / "lw600"
NOTE = " [NOT BIT-MATCHED]"
QWEN_UNREAD: set = set()
LINE2 = {"median": 0.022, "p99": 0.20}
LINE1_REL = 0.005

EDITS = [
    ('    pc = R.get("prefix_check") or {}\n    out["prefix"] = {}\n',
     '    pc = R.get("prefix_check") or {}\n    out["prefix"] = {}\n'
     '    if mk == "qwen27":  # R53d: addendum 4\n'
     '        _QWEN_PREFIX(r, R, mech, out, say, pctl, f3)\n'
     '        pc = {"__qwen__": {}}\n'),
    ('    for key in sorted(pc):\n        is_mean = key.endswith("|L0mean")\n',
     '    for key in sorted(pc):\n        if key == "__qwen__":  # R53d\n            continue\n        is_mean = key.endswith("|L0mean")\n'),
    ('        res[b]["unreadable"] = (res[b]["ctrl_ch2"] is not None and res[b]["ctrl_ch2"] < 0.85) or (res[b]["mean"] is not None and res[b]["mean"]["mass_a"] is not None and res[b]["mean"]["mass_a"] < 0.3)\n',
     '        res[b]["unreadable"] = (res[b]["ctrl_ch2"] is not None and res[b]["ctrl_ch2"] < 0.85) or (res[b]["mean"] is not None and res[b]["mean"]["mass_a"] is not None and res[b]["mean"]["mass_a"] < 0.3)\n'
     '        res[b]["unreadable"] = res[b]["unreadable"] or (mk == "qwen27" and b in _QWEN_UNREAD)  # R53d: addendum 4 line 2\n'),
]


def load_an():
    src = (HERE / "run53c_analyze.py").read_text()
    for a, b in EDITS:
        c = src.count(a)
        if c != 1:
            raise RuntimeError(f"R53d edit: anchor found {c} times: {a[:80]!r}")
        src = src.replace(a, b)
    mod = types.ModuleType("run53c_analyze_r53d")
    mod.__file__ = str(HERE / "run53c_analyze.py")
    mod.__dict__["_QWEN_PREFIX"] = qwen_prefix
    mod.__dict__["_QWEN_UNREAD"] = QWEN_UNREAD
    exec(compile(src, "<run53c_analyze patched for run53d>", "exec"), mod.__dict__)
    return mod


def qwen_prefix(r, R, mech, out, say, pctl, f3):
    say("\nPrefix check, Qwen, addendum 4 (replaces addendum 2's lines for Qwen only):")
    sm = json.loads((RES / "run53b_parts" / "qwen27_smoke_r53b.json").read_text())["r53"]["prefix_check"]
    ok1 = True
    for key in sorted(sm):
        ent = sm[key]
        if key == "clean":
            mx = max(max(v["max_but_last"], v["max_last"]) for v in ent.values())
            ok = mx == 0.0
            ok1 = ok1 and ok
            say(f"  line 1 (Run 53b smoke) clean: largest |difference| over captured layers {mx:.3g} (exactly equal required) -> {'ok' if ok else 'FAIL'}")
            continue
        band = key.split("|")[0]
        first = str(sm_bands(band))
        v = ent.get(first) or {}
        rel = v.get("rel") or []
        ss = v.get("sel_same") or [0, 0]
        ok = bool(rel) and max(rel) < LINE1_REL and ss[1] > 0 and ss[0] == ss[1]
        ok1 = ok1 and ok
        say(f"  line 1 (Run 53b smoke) {key} L{first}: max relative difference {max(rel) if rel else float('nan'):.3g} over {len(rel)} positions (< {LINE1_REL} at every "
            f"position required), same ten vectors {ss[0]}/{ss[1]} -> {'ok' if ok else 'FAIL'}")
    mech.append(("Qwen prefix line 1 (addendum 4, Run 53b smoke)", ok1, ""))
    pc = R.get("prefix_check") or {}
    bands = {}
    for key in sorted(pc):
        if key == "clean":
            ent = pc[key]
            say(f"  production clean (reported): " + "; ".join(f"L{l}: max |diff| {max(v['max_but_last'], v['max_last']):.3g}" for l, v in sorted(ent.items(), key=lambda t: int(t[0]))))
            continue
        band, arm = key.split("|")
        first = str(r["bands"][band][0])
        q = pctl(pc[key][first].get("rel") or [])
        ok = q[3] > 0 and q[0] <= LINE2["median"] and q[1] <= LINE2["p99"]
        bands.setdefault(band, []).append(ok)
        ss = pc[key][first].get("sel_same") or [0, 0]
        say(f"  line 2 (production) {key:16s} L{first}: relative difference median {q[0]:.4g} (<= {LINE2['median']}), p99 {q[1]:.4g} (<= {LINE2['p99']}), max {q[2]:.3g}, "
            f"n {q[3]}; same ten vectors {ss[0]}/{ss[1]} (reported) -> {'ok' if ok else 'FAIL: band UNREADABLE'}")
        out.setdefault("prefix", {})[key] = {"median": q[0], "p99": q[1], "max": q[2], "n": q[3], "ok": ok, "sel_same": ss}
    QWEN_UNREAD.clear()
    QWEN_UNREAD.update(b for b, oks in bands.items() if not all(oks))
    say(f"  Qwen bands UNREADABLE by line 2: {sorted(QWEN_UNREAD) or 'none'}. Bands without an L0 arm (BRIDGE-OUT only, LATE-W 40-59) have no prefix record.")
    out["qwen_prefix_unreadable"] = sorted(QWEN_UNREAD)


def sm_bands(band):
    return {"MID": 40, "HEAVY": 28, "EARLY-O": 24, "EM": 24, "LATE-P": 48, "FULL": 24}[band]


def main(argv):
    AN = load_an()
    forms = json.loads((HERE / "data" / "run52b_forms_v2.json").read_text())["items"]
    summ = {"stage": "run", "addendum": 4, "models": {}}
    AN.OUT.clear()
    AN.say("Run 53d analysis (run). Pre-registration LW600_prereg_run53.md + addenda 1, 2, 3 and 4 (Qwen's prefix rule). No new model call; files of Run 53c.")
    import contextlib
    import io

    seg = {}
    for mk in AN.MODELS:
        r = AN.load(str(RES / "run53c_parts" / f"{mk}_run_r53c.json"))
        ref52 = AN.load(str(RES / "run52_parts" / f"{mk}_run_r52.json"))
        ref34d = AN.load(str(RES / "run34d_parts" / "qwen27_run_34d.json")) if mk == "qwen27" else None
        ref52b = AN.load(str(RES / "run52b_parts" / f"{mk}_run_r52b.json"))
        i0 = len(AN.OUT)
        with contextlib.redirect_stdout(io.StringIO()):
            summ["models"][mk] = AN.analyse_model(mk, r, forms, ref52, ref34d, ref52b, False, summ)
        seg[mk] = (i0, len(AN.OUT))
    i0, i1 = seg["qwen27"]
    keys = ("LABEL READING", "-> Reading 1:", "Reading 5 (", "CREDENCE W", "Gemma early band")
    for k in range(i0, i1):
        if any(x in AN.OUT[k] for x in keys):
            AN.OUT[k] = AN.OUT[k] + NOTE
    summ["models"]["qwen27"]["note"] = "NOT BIT-MATCHED (addendum 4)"
    txt = "\n".join(AN.OUT) + "\n"
    print(txt)
    # Gemma's part identical to run53c_summary.txt
    old = (RES / "run53c_summary.txt").read_text()
    g_new = "\n".join(AN.OUT[seg["gemma27"][0]:seg["gemma27"][1]])
    g_old = old[old.index("\n" + "=" * 110 + "\nGemma"):].strip("\n")
    same = g_new.strip("\n") == g_old.strip("\n")
    msg = f"\nGemma's part identical to run53c_summary.txt: {same}"
    print(msg)
    txt += msg + "\n"
    if "--no-write" not in argv:
        (RES / "run53d_summary.txt").write_text(txt)
        (RES / "run53d_summary.json").write_text(json.dumps(summ, indent=1, default=str))
        print("wrote run53d_summary.txt / .json")


if __name__ == "__main__":
    main(sys.argv[1:])
