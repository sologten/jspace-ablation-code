"""Launch, poll and fetch Run 55 (experiments/lw600/run55_probe.py) on Modal. Stdlib + modal only (runs in the VM's mvenv). Run 49's launcher
pattern with Run 55's app, functions, calls file, results folder and limits.

Every command needs:  . $HOME/mvenv/bin/activate && export MODAL_CONFIG_PATH=<workspace>/modal.toml && cd <workspace>
Deploy (from the workspace root) with the stage's Modal timeouts:
  LW600_APP55=lw600-r55 LW600_T55S=<smoke timeout> LW600_T55P=<production timeout> modal deploy experiments/lw600/run55_probe.py
  python3 experiments/lw600/run55_launch.py check
  python3 experiments/lw600/run55_launch.py spawn qwen27 smoke --deployed-timeout N   -> call qwen27/smk_r55 (function run55_smoke, stage "smk")
  python3 experiments/lw600/run55_launch.py plan [run|run2]                           -> the worst-case arithmetic, appended to run55_calls.txt
  python3 experiments/lw600/run55_launch.py spawn qwen27 run --deployed-timeout N     -> call qwen27/run_r55 (stage 1 production)
  python3 experiments/lw600/run55_launch.py spawn qwen27 run2 --deployed-timeout N    -> call qwen27/run2_r55 (stage 2; arms from
                                                                                        data/run55_stage2_arms.json, written when Run 54 is done)
  python3 experiments/lw600/run55_launch.py status | fetch | spend | partial [smk_r55|run_r55|run2_r55]
One call per stage: a second is refused (calls file, saved result, per-stage count). Production is refused without a recorded smoke call or
without the plan lines for the stage in run55_calls.txt, and when the run's worst case is above the cap: smoke (billed spend once
run55_spend.json has a check after the smoke, else its worst case) + stage 1 worst case + stage 2 worst case <= CAP_USD $4.00
(LW600_prereg_run55.md, Cost). Worst case of a call = (Modal timeout + startup timeout 90 s) x $0.095 per container-minute.
fetch writes results/lw600/run55_parts/qwen27_<stage>_r55.json; spend writes results/lw600/run55_spend.json (the app lw600-r55 exactly,
today's and yesterday's UTC bills).
"""
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

APP = os.environ.get("LW600_APP55", "lw600-r55")
PREFIX = "lw600-r55"
FNS = {"smoke": "run55_smoke", "run": "run55", "run2": "run55"}
STAGE_ARG = {"smoke": "smk", "run": "run", "run2": "run2"}
TAG = "_r55"
VOL = "paperA-results"
HERE = Path(__file__).resolve().parent
WS = HERE.parents[1]
CALLS = HERE / "run55_calls.txt"
RES = WS / "results" / "lw600" / "run55_parts"
SPEND = WS / "results" / "lw600" / "run55_spend.json"
ALPHA = WS / "results" / "lw600" / "run49_alpha.json"
RUN20B = WS / "results" / "lw600" / "run20_parts" / "qwen27_run_B.json"
KEEP = HERE / "data" / "run15_keep_items.json"
STAGE2_ARMS = HERE / "data" / "run55_stage2_arms.json"
MODAL_TIMEOUT = {"smoke": 480, "run": 1150, "run2": 600}  # run / run2 fixed from the smoke's timings before the plan lines are written
GUARD = {"smoke": (360.0, 400.0)}  # t_max, t_hard (seconds from container start); production: timeout - 300 / - 200
STARTUP_TIMEOUT_S = 90
USD_PER_MIN = 0.095
CAP_USD = 4.0
MAX_CALLS = {"smoke": 1, "run": 1, "run2": 1}


def limits(stage: str):
    return GUARD.get(stage) or (MODAL_TIMEOUT[stage] - 300.0, MODAL_TIMEOUT[stage] - 200.0)


def logged():
    if not CALLS.exists():
        return []
    return [(p[1], p[2]) for p in (line.split() for line in CALLS.read_text().splitlines()) if len(p) >= 3 and p[0] == "spawned"]


def stage_of(name: str) -> str:
    s = name.split("/", 1)[1]
    return "smoke" if s.startswith("smk") else ("run2" if s.startswith("run2") else "run")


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


def _opt(argv, name, default=None):
    return argv[argv.index(name) + 1] if name in argv else default


def _vol_get(remote: str):
    with tempfile.TemporaryDirectory() as td:
        dst = Path(td) / "f.json"
        r = subprocess.run(["modal", "volume", "get", "--force", VOL, remote, str(dst)], capture_output=True, text=True)
        if r.returncode != 0 or not dst.exists():
            return None, (r.stderr or r.stdout)[-400:]
        return json.loads(dst.read_text()), None


def worst_usd(stage: str) -> float:
    return (MODAL_TIMEOUT[stage] + STARTUP_TIMEOUT_S) / 60 * USD_PER_MIN


def smoke_cost():
    """(usd, source): the latest billed spend checked after the smoke call, else the smoke's worst case"""
    if SPEND.exists():
        h = json.loads(SPEND.read_text()).get("checks", [])
        h = [x for x in h if x.get("after_smoke")]
        if h:
            return float(h[-1]["run55_usd"]), f"billed {h[-1]['utc']}"
    return worst_usd("smoke"), "worst case"


def whole_run():
    sc, src = smoke_cost()
    return sc + worst_usd("run") + worst_usd("run2"), sc, src


def arithmetic() -> list:
    tot, sc, src = whole_run()
    L = [f"# worst case at ${USD_PER_MIN} per container-minute, (Modal timeout + startup timeout {STARTUP_TIMEOUT_S} s) per call:"]
    for s in ("smoke", "run", "run2"):
        L.append(f"#   {s}: ({MODAL_TIMEOUT[s]} + {STARTUP_TIMEOUT_S}) s = {(MODAL_TIMEOUT[s] + STARTUP_TIMEOUT_S) / 60:.3f} min x ${USD_PER_MIN} = "
                 f"${worst_usd(s):.4f} (t_max {limits(s)[0]:.0f} s, t_hard {limits(s)[1]:.0f} s)")
    L.append(f"#   smoke counted at ${sc:.4f} ({src})")
    L.append(f"#   whole run (smoke + stage 1 + stage 2) ${tot:.4f} <= cap ${CAP_USD:.2f}: {tot <= CAP_USD}")
    return L


def build_cfg(stage: str) -> dict:
    t_max, t_hard = limits(stage)
    b20 = json.loads(RUN20B.read_text())
    keep = json.loads(KEEP.read_text())["keep_items"]
    if keep != b20["items"]["keep_items"]:
        raise SystemExit("keep list differs from Run 20 B's")
    a = json.loads(ALPHA.read_text())
    cfg = {"tag": TAG, "parts": "B", "t_max": t_max, "t_hard": t_hard, "load_kill": 150, "text_parts": [], "hard": b20["hard"], "keep_items": keep,
           "r49_alpha": float(a["alpha"])}
    if stage == "run2":
        if not STAGE2_ARMS.exists():
            raise SystemExit(f"{STAGE2_ARMS.name} does not exist (stage 2 waits for Run 54's doses)")
        cfg["arms55"] = json.loads(STAGE2_ARMS.read_text())["arms55"]
        cfg["r45_clean"] = False
    return cfg


def dup_reason(name: str):
    if any(n == name for _, n in logged()):
        return f"{name} was already spawned (see {CALLS.name})"
    model, stage_tag = name.split("/", 1)
    if (RES / f"{model}_{stage_tag}.json").exists():
        return f"{name} already has a saved result"
    stage = stage_of(name)
    n_same = sum(1 for _, n in logged() if stage_of(n) == stage)
    if n_same >= MAX_CALLS[stage]:
        return f"the {stage} stage already has {n_same} call(s) in {CALLS.name} (at most {MAX_CALLS[stage]})"
    return None


def _spawn(model: str, stage: str, deployed: int):
    import modal

    if stage not in MODAL_TIMEOUT:
        raise SystemExit(f"stage must be one of {sorted(MODAL_TIMEOUT)}")
    if deployed != MODAL_TIMEOUT[stage]:
        raise SystemExit(f"--deployed-timeout {deployed} is not the {stage} timeout {MODAL_TIMEOUT[stage]}; redeploy")
    tot = whole_run()[0]
    if tot > CAP_USD:
        raise SystemExit(f"worst case ${tot:.2f} is above the ${CAP_USD:.2f} cap")
    if stage != "smoke":
        if not any(stage_of(n) == "smoke" for _, n in logged()):
            raise SystemExit("no smoke call recorded")
        if stage == "run2" and not any(stage_of(n) == "run" for _, n in logged()):
            raise SystemExit("no stage 1 production call recorded")
        txt = CALLS.read_text() if CALLS.exists() else ""
        if f"plan {stage}: whole run (smoke + stage 1 + stage 2) ${tot:.4f}" not in txt:
            raise SystemExit(f"the plan lines for {stage} (worst-case arithmetic with the current timeouts) are not in the calls file; run 'plan {stage}'")
    name = f"{model}/{STAGE_ARG[stage]}{TAG}"
    why = dup_reason(name)
    if why:
        raise SystemExit(why)
    cfg = build_cfg(stage)
    fn = FNS[stage]
    call = modal.Function.from_name(APP, fn).spawn(model, STAGE_ARG[stage], json.dumps(cfg))
    shown = {k: v for k, v in cfg.items() if k not in ("hard", "keep_items")}
    with open(CALLS, "a") as f:
        f.write(f"spawned {call.object_id} {name} app={APP} fn={fn} modal_timeout={deployed} cfg={json.dumps(shown, separators=(',', ':'))} "
                f"(+ hard {len(cfg['hard'])}, keep_items {len(cfg['keep_items'])}) {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}\n")
    print(CALLS.read_text().splitlines()[-1], flush=True)


def _bill(period: str):
    r = subprocess.run(["modal", "billing", "report", "--for", period, "--json"], capture_output=True, text=True)
    try:
        return json.loads(r.stdout)
    except Exception:  # noqa: BLE001
        return []


def main(argv) -> None:
    if not argv:
        raise SystemExit(__doc__)
    c = argv[0]
    if c == "check":
        print(f"calls: {logged() or 'none'}")
        for st in ("smoke", "run", "run2"):
            nm = f"qwen27/{STAGE_ARG[st]}{TAG}"
            print(f"{nm}: {dup_reason(nm) or 'not spawned'}; t_max/t_hard {limits(st)}; Modal timeout {MODAL_TIMEOUT[st]} s; worst ${worst_usd(st):.3f}")
        print("\n".join(arithmetic()))
    elif c == "plan":
        st = argv[1] if len(argv) > 1 else "run"
        L = arithmetic()
        L[-1] = L[-1].replace("#   whole run", f"#   plan {st}: whole run")
        with open(CALLS, "a") as f:
            f.write("\n".join(L) + f"  [{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}]\n")
        print("\n".join(L))
    elif c == "spawn":
        vals = {_opt(argv, "--deployed-timeout")} - {None}
        model, stage = [a for a in argv[1:] if not a.startswith("--") and a not in vals][:2]
        _spawn(model, stage, int(_opt(argv, "--deployed-timeout", "0")))
    elif c == "status":
        for fid, name in logged():
            st, res = _state(fid)
            extra = ""
            if isinstance(res, dict):
                extra = f" wall {res.get('wall55_s', 0) / 60:.1f} min, skipped {res.get('skipped')}, errors {list((res.get('errors') or {}))}"
            print(f"{fid} {name:16s} {st}{extra}", flush=True)
    elif c == "fetch":
        RES.mkdir(parents=True, exist_ok=True)
        for fid, name in logged():
            model, stage_tag = name.split("/", 1)
            dest = RES / f"{model}_{stage_tag}.json"
            if dest.exists():
                print(f"{name}: already saved")
                continue
            st, res = _state(fid)
            if st == "done" and isinstance(res, dict):
                dest.write_text(json.dumps(res))
                print(f"{name}: saved {dest.name} (wall {res.get('wall55_s', 0) / 60:.1f} min)")
            else:
                print(f"{name}: {st}")
    elif c == "partial":
        stage_tag = argv[1] if len(argv) > 1 else f"run{TAG}"
        RES.mkdir(parents=True, exist_ok=True)
        dest = RES / f"qwen27_{stage_tag}_partial.json"
        if dest.exists():
            raise SystemExit(f"{dest.name} exists; not overwritten")
        d, err = _vol_get(f"lw600/run55/h44/lw600/run44/qwen27/{stage_tag}/results.json")
        if d is None:
            print(f"{stage_tag}: no results file yet ({err})")
            return
        dest.write_text(json.dumps(d))
        print(f"wrote {dest.name}: wall {d.get('wall_s', 0) / 60:.1f} min, done {d.get('done')}")
        for line in d.get("log", [])[-14:]:
            print("  " + line[:300])
    elif c == "spend":
        rows = _bill("today") + _bill("yesterday")
        rr = [x for x in rows if str(x.get("description", "")) == PREFIX]
        tot = sum(float(x["cost"]) for x in rr)
        after_smoke = any(stage_of(n) == "smoke" for _, n in logged())
        before = not any(stage_of(n) == "run" for _, n in logged())
        print(f"Run 55 ({PREFIX}) billed ${tot:.4f} (today + yesterday UTC); after smoke {after_smoke}; before production: {before}")
        hist = json.loads(SPEND.read_text())["checks"] if SPEND.exists() else []
        hist.append({"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "run55_usd": tot, "after_smoke": after_smoke and before,
                     "before_production": before, "rows": rr})
        tmp = SPEND.with_suffix(".tmp")
        tmp.write_text(json.dumps({"source": f"modal billing report --for today/yesterday --json, the app {PREFIX}", "checks": hist}, indent=1))
        os.replace(tmp, SPEND)
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
