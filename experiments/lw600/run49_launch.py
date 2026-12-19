"""Launch, poll and fetch Run 49 (experiments/lw600/run49_probe.py) on Modal. Stdlib + modal only (runs in the VM's mvenv). Run 44's and
Run 46's launcher pattern with Run 49's app, functions, calls file, results folder and limits.

Every command needs:  . $HOME/mvenv/bin/activate && export MODAL_CONFIG_PATH=<workspace>/modal.toml && cd <workspace>
Deploy (from the workspace root) with both stages' Modal timeouts:
  LW600_APP49=lw600-r49 LW600_T49S=<smoke timeout> LW600_T49P=<production timeout> modal deploy experiments/lw600/run49_probe.py
  python3 experiments/lw600/run49_launch.py check
  python3 experiments/lw600/run49_launch.py spawn qwen27 smoke --deployed-timeout N   -> call qwen27/smk_r49 (function run49_smoke, stage "smk")
  python3 experiments/lw600/run49_launch.py alpha                                      -> results/lw600/run49_alpha.json from the fetched smoke result
  python3 experiments/lw600/run49_launch.py plan                                       -> the worst-case arithmetic, appended to run49_calls.txt
  python3 experiments/lw600/run49_launch.py spawn qwen27 run --deployed-timeout N     -> call qwen27/run_r49 (function run49, stage "run")
  python3 experiments/lw600/run49_launch.py status | fetch | spend | partial [smk_r49|run_r49]
One smoke call and one production call: a second of either is refused (calls file, saved result, per-stage count). Production is refused
without a recorded smoke call, without results/lw600/run49_alpha.json, without the plan lines in run49_calls.txt, or when the whole run's
worst case is above the cap. Worst case of a call = (Modal timeout + startup timeout 90 s) x $0.095 per container-minute; cap (CAP_USD) for
the smoke and the production call together (both at their worst case); $6.20 since LW600_prereg_run49_addendum4.md.
fetch writes results/lw600/run49_parts/qwen27_<stage>_r49.json; spend writes results/lw600/run49_spend.json (the app lw600-r49 exactly,
today's and yesterday's UTC bills).
"""
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

APP = os.environ.get("LW600_APP49", "lw600-r49")
PREFIX = "lw600-r49"
FNS = {"smoke": "run49_smoke", "run": "run49"}
STAGE_ARG = {"smoke": "smk", "run": "run"}
TAG = "_r49"
VOL = "paperA-results"
HERE = Path(__file__).resolve().parent
WS = HERE.parents[1]
CALLS = HERE / "run49_calls.txt"
RES = WS / "results" / "lw600" / "run49_parts"
SPEND = WS / "results" / "lw600" / "run49_spend.json"
ALPHA = WS / "results" / "lw600" / "run49_alpha.json"
RUN20B = WS / "results" / "lw600" / "run20_parts" / "qwen27_run_B.json"
KEEP = HERE / "data" / "run15_keep_items.json"
MODAL_TIMEOUT = {"smoke": 420, "run": 3150}  # run: 1900 until addendum 4 raised the cap
LIMITS = {"smoke": (300.0, 340.0), "run": (MODAL_TIMEOUT["run"] - 450.0, MODAL_TIMEOUT["run"] - 300.0)}  # t_max, t_hard
STARTUP_TIMEOUT_S = 90
USD_PER_MIN = 0.095
CAP_USD = 6.2  # LW600_prereg_run49_addendum4.md (was 4.0)
MAX_CALLS = {"smoke": 1, "run": 1}


def logged():
    if not CALLS.exists():
        return []
    return [(p[1], p[2]) for p in (line.split() for line in CALLS.read_text().splitlines()) if len(p) >= 3 and p[0] == "spawned"]


def stage_of(name: str) -> str:
    return "smoke" if name.split("/", 1)[1].startswith("smk") else "run"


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


def worst_usd(stage=None) -> float:
    st = [stage] if stage else list(MODAL_TIMEOUT)
    return sum((MODAL_TIMEOUT[s] + STARTUP_TIMEOUT_S) / 60 * USD_PER_MIN for s in st)


def arithmetic() -> list:
    L = [f"# worst case at ${USD_PER_MIN} per container-minute, (Modal timeout + startup timeout {STARTUP_TIMEOUT_S} s) per call:"]
    for s in ("smoke", "run"):
        L.append(f"#   {s}: ({MODAL_TIMEOUT[s]} + {STARTUP_TIMEOUT_S}) s = {(MODAL_TIMEOUT[s] + STARTUP_TIMEOUT_S) / 60:.3f} min x ${USD_PER_MIN} = ${worst_usd(s):.4f}"
                 f" (t_max {LIMITS[s][0]:.0f} s, t_hard {LIMITS[s][1]:.0f} s)")
    L.append(f"#   whole run (one smoke + one production call) ${worst_usd():.4f} <= cap ${CAP_USD:.2f}: {worst_usd() <= CAP_USD}")
    return L


def build_cfg(stage: str) -> dict:
    t_max, t_hard = LIMITS[stage]
    b20 = json.loads(RUN20B.read_text())
    keep = json.loads(KEEP.read_text())["keep_items"]
    if keep != b20["items"]["keep_items"]:
        raise SystemExit("keep list differs from Run 20 B's")
    cfg = {"tag": TAG, "parts": "B", "t_max": t_max, "t_hard": t_hard, "load_kill": 150, "text_parts": ["csub"], "hard": b20["hard"], "keep_items": keep}
    if stage == "smoke":
        cfg["r49_calibrate"] = True
    else:
        a = json.loads(ALPHA.read_text())
        cfg["r49_alpha"] = float(a["alpha"])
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

    if stage not in LIMITS:
        raise SystemExit(f"stage must be one of {sorted(LIMITS)}")
    if deployed != MODAL_TIMEOUT[stage]:
        raise SystemExit(f"--deployed-timeout {deployed} is not the {stage} timeout {MODAL_TIMEOUT[stage]}; redeploy")
    if worst_usd() > CAP_USD:
        raise SystemExit(f"worst case ${worst_usd():.2f} is above the ${CAP_USD:.2f} cap")
    if any(stage_of(n) == "run" for _, n in logged()):
        raise SystemExit(f"a production call is already listed in {CALLS.name}: no further spawn")
    if stage == "run":
        if not any(stage_of(n) == "smoke" for _, n in logged()):
            raise SystemExit("no smoke call recorded")
        if not ALPHA.exists():
            raise SystemExit(f"{ALPHA.name} does not exist (run 'alpha' after fetching the smoke result)")
        txt = CALLS.read_text() if CALLS.exists() else ""
        if f"whole run (one smoke + one production call) ${worst_usd():.4f}" not in txt:
            raise SystemExit("the plan lines (worst-case arithmetic with the current timeouts) are not in the calls file; run 'plan'")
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
        for st in ("smoke", "run"):
            nm = f"qwen27/{STAGE_ARG[st]}{TAG}"
            print(f"{nm}: {dup_reason(nm) or 'not spawned'}; t_max/t_hard {LIMITS[st]}; Modal timeout {MODAL_TIMEOUT[st]} s; worst ${worst_usd(st):.3f}")
        print("\n".join(arithmetic()))
        print(f"alpha file: {ALPHA.exists()}")
    elif c == "plan":
        L = arithmetic()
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
                extra = f" wall {res.get('wall_s', 0) / 60:.1f} min, skipped {res.get('skipped')}, errors {list((res.get('errors') or {}))}"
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
                print(f"{name}: saved {dest.name} (wall {res.get('wall_s', 0) / 60:.1f} min)")
            else:
                print(f"{name}: {st}")
    elif c == "alpha":
        src = RES / f"qwen27_smk{TAG}.json"
        if ALPHA.exists():
            raise SystemExit(f"{ALPHA.name} exists already")
        d = json.loads(src.read_text())
        cal = d["r49"]["calibration"]
        out = {"alpha": cal["alpha"], "ratio_heavy": cal["ratio_heavy"], "ratio_control": cal["ratio_control"], "band": "28-59", "k": 10, "mu": "chat",
               "how": ("lesion_formats.calibrate's logic in the Run 49 smoke call (run49_probe.py hook): realised mean ||delta||/||h|| (step-free "
                       "forward pass, every real position, mean over the band's layers, prompt-weighted) on Run 20's 100 chat-wrapped neutral texts "
                       "(csub); HEAVY = jin 28-59 k10 chat means; CONTROL = mms 28-59 k10 chat means (run44_probe._mms_edit_u); alpha 0.35 and 0.6, "
                       f"then log-log secant steps until within CAL_TOL {cal['tol']} (relative); the closest trial kept. within_tol {cal['within_tol']}, "
                       f"rel {cal['rel']:.4f}, {len(cal['trials'])} trials"),
               "trials": cal["trials"], "source": f"results/lw600/run49_parts/{src.name}"}
        ALPHA.write_text(json.dumps(out, indent=1))
        print(json.dumps({k: v for k, v in out.items() if k != "trials"}, indent=1))
    elif c == "partial":
        stage_tag = argv[1] if len(argv) > 1 else f"run{TAG}"
        RES.mkdir(parents=True, exist_ok=True)
        d, err = _vol_get(f"lw600/run44/qwen27/{stage_tag}/results.json")
        if d is None:
            print(f"{stage_tag}: no results file yet ({err})")
            return
        (RES / f"qwen27_{stage_tag}_partial.json").write_text(json.dumps(d))
        print(f"wrote qwen27_{stage_tag}_partial.json: wall {d.get('wall_s', 0) / 60:.1f} min, done {d.get('done')}")
        for line in d.get("log", [])[-14:]:
            print("  " + line[:300])
    elif c == "spend":
        rows = _bill("today") + _bill("yesterday")
        rr = [x for x in rows if str(x.get("description", "")) == PREFIX]
        tot = sum(float(x["cost"]) for x in rr)
        before = not any(stage_of(n) == "run" for _, n in logged())
        print(f"Run 49 ({PREFIX}) billed ${tot:.4f} (today + yesterday UTC); before production: {before}")
        hist = json.loads(SPEND.read_text())["checks"] if SPEND.exists() else []
        hist.append({"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "run49_usd": tot, "before_production": before, "rows": rr})
        SPEND.write_text(json.dumps({"source": f"modal billing report --for today/yesterday --json, the app {PREFIX}", "checks": hist}, indent=1))
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
