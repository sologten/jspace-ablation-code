"""Launch, poll and fetch Run 50b (experiments/lw600/run50b_probe.py) on Modal. Stdlib + modal only (the VM's mvenv). run50_launch.py's code
with Run 50b's app, functions, limits, calls file and results folder (run50_launch.py is not modified).

Every command needs:  . $HOME/mvenv/bin/activate && export MODAL_CONFIG_PATH=<workspace>/modal.toml && cd <workspace>
Deploy once:  LW600_APP50B=lw600-r50b modal deploy experiments/lw600/run50b_probe.py

  python3 experiments/lw600/run50b_launch.py check
  python3 experiments/lw600/run50b_launch.py spawn smoke [--swm-open box|paren]   one call qwen27/smoke_r50b (SWM is skipped without --swm-open)
  python3 experiments/lw600/run50b_launch.py project                  results/lw600/run50b_proj.json from the smoke result
  python3 experiments/lw600/run50b_launch.py spawn run --swm-open box|paren   three calls qwen27/run_r50b_c0..c2 (function run50b), one launch
  python3 experiments/lw600/run50b_launch.py status | fetch | spend | others | partial <stage_tag>
One smoke call and one production launch of at most three containers; a second of either is refused. Cap $9.00 for Run 50b.
Worst case at $0.095 per container-minute, (Modal timeout + 90 s startup timeout) per call: smoke (540 + 90) s = $0.9975; production
3 x (1590 + 90) s = 3 x $2.66 = $7.98; whole run $8.9775 <= $9.00.
"""
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

APP = os.environ.get("LW600_APP50B", "lw600-r50b")
FNS = {"smoke": "run50b_smoke", "run": "run50b"}
VOL = "paperA-results"
HERE = Path(__file__).resolve().parent
WS = HERE.parents[1]
CALLS = HERE / "run50b_calls.txt"
RES = WS / "results" / "lw600" / "run50b_parts"
PROJ = WS / "results" / "lw600" / "run50b_proj.json"
ALPHA = WS / "results" / "lw600" / "run49_alpha.json"
R44 = WS / "results" / "lw600" / "run44_parts" / "qwen27_run.json"
MODAL_TIMEOUT_S = {"smoke": 540, "run": 1590}
LIMITS = {"smoke": (470.0, 490.0), "run": (1490.0, 1530.0)}  # t_hard (no game starts if its projection passes it), t_kill (a running game stops)
STARTUP_TIMEOUT_S = 90
USD_PER_MIN = 0.095
CAP_USD = 9.0
N_CONTAINERS = {"smoke": 1, "run": 3}
GROUPS = [["INTACT", "CONTROL", "LIGHT"], ["HEAVY", "LATE"], ["EARLY", "MEDIUM", "HEAVY-ZERO"]]
GEN_ARMS = ("INTACT", "CONTROL", "HEAVY", "LATE")
SMOKE_ARMS = ["INTACT", "HEAVY"]
SWM_OPEN = {"v": None}
TIMING = [["INTACT", [500, 1500, 3000, 4500]], ["HEAVY", [500, 1500, 3000, 4500]], ["LIGHT", [3000]]]
N_LAYERS = {"INTACT": 0, "CONTROL": 32, "HEAVY": 32, "LATE": 12, "EARLY": 16, "LIGHT": 7, "MEDIUM": 17, "HEAVY-ZERO": 32}
GAMES = {"INTACT": 3, "CONTROL": 3, "HEAVY": 3, "LATE": 3, "EARLY": 3, "LIGHT": 3, "MEDIUM": 3, "HEAVY-ZERO": 1}


def logged():
    if not CALLS.exists():
        return []
    return [(p[1], p[2]) for p in (line.split() for line in CALLS.read_text().splitlines()) if len(p) >= 3 and p[0] == "spawned"]


def worst_usd(stage=None) -> float:
    st = [stage] if stage else list(MODAL_TIMEOUT_S)
    return sum(N_CONTAINERS[s] * (MODAL_TIMEOUT_S[s] + STARTUP_TIMEOUT_S) / 60 * USD_PER_MIN for s in st)


def arithmetic() -> str:
    sm = (MODAL_TIMEOUT_S["smoke"] + STARTUP_TIMEOUT_S) / 60 * USD_PER_MIN
    rn = (MODAL_TIMEOUT_S["run"] + STARTUP_TIMEOUT_S) / 60 * USD_PER_MIN
    return (f"cost-arithmetic rate ${USD_PER_MIN} per container-minute (H100), worst case = (Modal timeout + {STARTUP_TIMEOUT_S} s startup timeout) "
            f"per call: smoke run50b_smoke timeout {MODAL_TIMEOUT_S['smoke']} s -> {MODAL_TIMEOUT_S['smoke'] + STARTUP_TIMEOUT_S} s = "
            f"{(MODAL_TIMEOUT_S['smoke'] + STARTUP_TIMEOUT_S) / 60:.3f} min x {USD_PER_MIN} = ${sm:.4f}; production run50b x {N_CONTAINERS['run']} containers, "
            f"timeout {MODAL_TIMEOUT_S['run']} s -> {MODAL_TIMEOUT_S['run'] + STARTUP_TIMEOUT_S} s = {(MODAL_TIMEOUT_S['run'] + STARTUP_TIMEOUT_S) / 60:.3f} min "
            f"x {USD_PER_MIN} = ${rn:.4f} each, ${N_CONTAINERS['run'] * rn:.4f} together; whole run ${worst_usd():.4f} <= cap ${CAP_USD:.2f}")


def _state(fid: str):
    import modal

    fc = modal.FunctionCall.from_id(fid)
    try:
        return "done", fc.get(timeout=0)
    except TimeoutError:
        return "running", None
    except modal.exception.OutputExpiredError:
        return "expired", None
    except Exception as e:  # noqa: BLE001
        return f"ERROR {type(e).__name__}: {str(e)[:300]}", None


def _vol_get(remote: str):
    with tempfile.TemporaryDirectory() as td:
        dst = Path(td) / "f.json"
        r = subprocess.run(["modal", "volume", "get", "--force", VOL, remote, str(dst)], capture_output=True, text=True)
        if r.returncode != 0 or not dst.exists():
            return None, (r.stderr or r.stdout)[-400:]
        return json.loads(dst.read_text()), None


def _json_tail(s: str):
    i = s.find("[")
    return json.loads(s[i:]) if i >= 0 else []


def smoke_cfg() -> dict:
    t_hard, t_kill = LIMITS["smoke"]
    r44 = json.loads(R44.read_text())
    return {"tag": "_r50b", "arms": SMOKE_ARMS, "anchors": True, "keep_items": r44["items"]["keep_items"], "hard": r44.get("hard", []),
            "t_hard": t_hard, "t_kill": t_kill, "load_kill": 240, "timing": TIMING, "timing_rapm": ["HEAVY"], "swm_smoke_turns": 10, "swm_open": SWM_OPEN["v"]}


def alpha49():
    if not ALPHA.exists():
        return None
    d = json.loads(ALPHA.read_text())
    if isinstance(d, (int, float)):
        return float(d)
    for k in ("alpha", "alpha_mms", "control_alpha", "CONTROL"):
        if isinstance(d.get(k), (int, float)):
            return float(d[k])
    raise SystemExit(f"{ALPHA.name}: no alpha key among {sorted(d)}")


def run_cfgs() -> list:
    t_hard, t_kill = LIMITS["run"]
    if SWM_OPEN["v"] not in ("box", "paren"):
        raise SystemExit("production needs --swm-open box|paren (the orchestrator's decision on the SWM opening)")
    a = alpha49()
    if a is None:
        raise SystemExit(f"{ALPHA} is missing: CONTROL has no alpha yet")
    if not PROJ.exists():
        raise SystemExit(f"{PROJ} is missing: run `project` after the smoke call")
    pj = json.loads(PROJ.read_text())
    if not pj.get("fits"):
        raise SystemExit(f"the projection says the design does not fit: {pj.get('verdict')}")
    return [{"tag": f"_r50b_c{i}", "arms": g, "alpha": a, "alpha_source": str(ALPHA.relative_to(WS)), "proj": pj["guard"], "t_hard": t_hard,
             "t_kill": t_kill, "load_kill": 240, "swm_open": SWM_OPEN["v"]} for i, g in enumerate(GROUPS)]


def _spawn(stage: str):
    import modal

    if stage not in FNS:
        raise SystemExit(f"stage must be one of {sorted(FNS)}")
    if worst_usd() > CAP_USD + 1e-9:
        raise SystemExit(f"worst case ${worst_usd():.2f} is above the ${CAP_USD:.2f} cap")
    calls = logged()
    if any(n.split("/", 1)[1].startswith("run") for _, n in calls):
        raise SystemExit(f"a production launch is already listed in {CALLS.name}: no further spawn")
    if stage == "smoke" and any(n.split("/", 1)[1].startswith("smoke") for _, n in calls):
        raise SystemExit(f"the smoke call is already listed in {CALLS.name}: a second smoke is refused")
    if stage == "run" and not any(n.split("/", 1)[1].startswith("smoke") for _, n in calls):
        raise SystemExit("no smoke call yet")
    cfgs = [smoke_cfg()] if stage == "smoke" else run_cfgs()
    if len(cfgs) > N_CONTAINERS[stage]:
        raise SystemExit("too many containers")
    names = [f"qwen27/{stage}{c['tag']}" for c in cfgs]
    for n in names:
        if (RES / f"{n.split('/', 1)[1]}.json").exists():
            raise SystemExit(f"{n} already has a saved result")
    text = CALLS.read_text() if CALLS.exists() else ""
    with open(CALLS, "a") as f:
        if "cost-arithmetic" not in text:
            f.write(arithmetic() + f" (written {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())})\n")
        if stage == "run":
            pj = json.loads(PROJ.read_text())
            f.write(f"production-check before the spawn: worst case whole run ${worst_usd():.4f} <= ${CAP_USD:.2f}; projected container seconds "
                    f"{pj.get('container_s')} against t_hard {LIMITS['run'][0]:.0f} s ({pj.get('verdict')}); CONTROL alpha {cfgs[0]['alpha']} from "
                    f"{ALPHA.name} ({time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())})\n")
    fn = modal.Function.from_name(APP, FNS[stage])
    for cfg, name in zip(cfgs, names):
        call = fn.spawn(json.dumps(cfg))
        short = {k: v for k, v in cfg.items() if k not in ("keep_items", "hard", "proj")}
        with open(CALLS, "a") as f:
            f.write(f"spawned {call.object_id} {name} app={APP} fn={FNS[stage]} timeout={MODAL_TIMEOUT_S[stage]} cfg={json.dumps(short, separators=(',', ':'))} "
                    f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}\n")
        print(CALLS.read_text().splitlines()[-1], flush=True)


# ------------------------------------------------------------------------------------------------ projection from the smoke call
def _fit(xs, ys):
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx if sxx else 0.0
    return my - b * mx, b


def project() -> dict:
    """time per game from the smoke call: one forced step per WCST / RAPM-mc / SWM(box) turn; cost per step a + b T fitted for INTACT and
    HEAVY on single rows, the other arms by their number of edited layers; the RAPM pass from the measured 30-row batch step"""
    sm = json.loads((RES / "smoke_r50b.json").read_text())
    tim = [r for r in (sm.get("timing") or []) if r.get("rows") == 1]
    I = [(r["T"], r["sec_per_step"]) for r in tim if r["arm"] == "INTACT"]
    H = [(r["T"], r["sec_per_step"]) for r in tim if r["arm"] == "HEAVY"]
    a0, a1 = _fit([t for t, _ in I], [s for _, s in I])
    b0, b1 = _fit([t for t, _ in H], [s for _, s in H])

    def cost(arm, T):
        ia = a0 + a1 * T
        if N_LAYERS[arm] == 0:
            return ia
        return 2 * ia + N_LAYERS[arm] * (((b0 + b1 * T) - 2 * ia) / 32.0)

    chk = [{"arm": r["arm"], "T": r["T"], "measured": r["sec_per_step"], "model": cost(r["arm"], r["T"])} for r in tim]
    rb = [r for r in (sm.get("timing") or []) if r.get("rows", 1) > 1]
    rb_heavy = rb[0]["sec_per_step"] if rb else 30 * cost("HEAVY", 260)
    rb_T = rb[0]["T_max"] if rb else 260
    g = {(x["arm"], x["test"], x.get("mode")): x for x in sm["games"]}
    w = g.get(("INTACT", "wcst", "forced"))["turns"]
    T0 = w[0]["n_prompt"]
    dT = (w[-1]["n_prompt"] - T0) / max(1, len(w) - 1)
    sw = g.get(("INTACT", "swm", "forced"))
    st = sw["turns"] if sw else []
    S0 = st[0]["n_prompt"] if st else 160
    dS = ((st[-1]["n_prompt"] - S0) / max(1, len(st) - 1)) if len(st) > 1 else 35
    swm_steps = 1 if (sm["cfg"].get("swm_open") in (None, "box")) else 8

    def game_s(arm, test):
        if test == "wcst":
            return sum(cost(arm, T0 + i * dT) for i in range(64))
        if test == "swm":
            return sum(swm_steps * cost(arm, S0 + i * dS) for i in range(37))
        scale = cost(arm, rb_T) / cost("HEAVY", rb_T)
        return rb_heavy * scale * (1 if test == "rapm_mc" else 16)

    guard, cont = {}, []
    overhead = float(sm.get("load_s") or 70) + 30
    for grp in GROUPS:
        tot = overhead
        for arm in grp:
            for test in ("rapm_mc", "rapm_gen", "swm", "wcst"):
                if test == "rapm_gen" and arm not in GEN_ARMS:
                    continue
                ng = 1 if test.startswith("rapm") else GAMES[arm]
                e_ = game_s(arm, test)
                guard[f"{arm}|{test}"] = round(e_, 1)
                tot += ng * e_
        cont.append({"group": grp, "expected_s": round(tot)})
    fits = all(c["expected_s"] <= LIMITS["run"][0] for c in cont)
    verdict = ("fits: every container's expected time is under t_hard" if fits else
               "does not fit: " + str([c for c in cont if c["expected_s"] > LIMITS["run"][0]]))
    out = {"fit_intact": [a0, a1], "fit_heavy": [b0, b1], "check": chk, "rapm_batch_heavy_s": rb_heavy, "turns": {"wcst_T0": T0, "wcst_dT": dT,
           "swm_T0": S0, "swm_dT": dS, "swm_steps": swm_steps}, "guard": guard, "containers": cont, "container_s": [c["expected_s"] for c in cont],
           "fits": fits, "verdict": verdict, "t_hard": LIMITS["run"][0]}
    PROJ.write_text(json.dumps(out, indent=1))
    return out


def main(argv) -> None:
    if not argv:
        raise SystemExit(__doc__)
    c = argv[0]
    if c == "check":
        print(f"calls file {CALLS.name}: {logged() or 'no Run 50b call yet'}")
        print(f"saved results in {RES}: {sorted(p.name for p in RES.glob('*.json')) if RES.exists() else 'none'}")
        print(arithmetic())
        print(f"CONTROL alpha: {alpha49()}  ({ALPHA.name} {'present' if ALPHA.exists() else 'missing'})")
        print(f"projection file: {'present' if PROJ.exists() else 'missing'}")
    elif c == "spawn":
        if "--swm-open" in argv:
            SWM_OPEN["v"] = argv[argv.index("--swm-open") + 1]
        _spawn(argv[1])
    elif c == "project":
        out = project()
        print(json.dumps({k: out[k] for k in ("fit_intact", "fit_heavy", "check", "rapm_batch_heavy_s", "turns", "containers", "verdict")}, indent=1))
        print("guard (expected s per game):", json.dumps(out["guard"]))
    elif c == "status":
        for fid, name in logged():
            st, res = _state(fid)
            extra = ""
            if isinstance(res, dict):
                extra = f" wall {res.get('wall_s', 0) / 60:.1f} min, games {len(res.get('games', []))}, stop {res.get('mechanical_stop')}"
            print(f"{fid} {name:22s} {st}{extra}", flush=True)
    elif c == "fetch":
        RES.mkdir(parents=True, exist_ok=True)
        for fid, name in logged():
            stage_tag = name.split("/", 1)[1]
            dest = RES / f"{stage_tag}.json"
            if dest.exists():
                print(f"{fid} {name}: already saved {dest.name}")
                continue
            st, res = _state(fid)
            if st == "done" and isinstance(res, dict):
                dest.write_text(json.dumps(res))
                print(f"{fid} {name}: saved {dest.name} (wall {res.get('wall_s', 0) / 60:.1f} min)")
            else:
                print(f"{fid} {name}: {st}")
    elif c == "partial":
        stage_tag = argv[1] if len(argv) > 1 else "smoke_r50b"
        RES.mkdir(parents=True, exist_ok=True)
        d, err = _vol_get(f"lw600/run50b/{stage_tag}/results.json")
        if d is None:
            print(f"{stage_tag}: no results file yet ({err})")
            return
        dest = RES / f"{stage_tag}_partial.json"
        dest.write_text(json.dumps(d))
        print(f"wrote {dest.name}: wall {d.get('wall_s', 0) / 60:.1f} min, done {d.get('done')}")
        for line in d.get("log", [])[-16:]:
            print("  " + line[:300])
    elif c == "others":
        apps = _json_tail(subprocess.run(["modal", "app", "list", "--json"], capture_output=True, text=True).stdout)
        busy = [a for a in apps if str(a.get("description", "")).startswith("lw600") and str(a.get("tasks", "0")) not in ("0", "")]
        print("lw600 apps with running containers:", [(a["description"], a["tasks"]) for a in busy] or "none")
    elif c == "spend":
        first = [l.split()[-1][:10] for l in CALLS.read_text().splitlines() if l.startswith("spawned")] if CALLS.exists() else []
        start = min(first) if first else time.strftime("%Y-%m-%d", time.gmtime())
        r = subprocess.run(["modal", "billing", "report", "--start", start, "--resolution", "h", "--json"], capture_output=True, text=True)
        rows = json.loads(r.stdout)
        mine = [x for x in rows if str(x.get("description", "")) == APP]
        tot = sum(float(x["cost"]) for x in mine)
        lw = sum(float(x["cost"]) for x in rows if str(x.get("description", "")).startswith("lw600"))
        print(f"Run 50b ({APP}) since {start}: ${tot:.2f}; all lw600 apps since {start}: ${lw:.2f}")
        dest = RES.parent / "run50b_spend.json"
        hist = json.loads(dest.read_text())["checks"] if dest.exists() else []
        hist.append({"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "run50b_usd": tot, "lw600_since_start_usd": lw, "rows": mine})
        dest.write_text(json.dumps({"source": f"modal billing report --start {start} --resolution h --json (complete hours only), the app {APP} exactly", "checks": hist}, indent=1))
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
