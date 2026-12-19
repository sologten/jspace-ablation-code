"""Launch, poll and fetch Run 44 (experiments/lw600/run44_probe.py) on Modal. Stdlib + modal only (runs in the VM's mvenv).

Every command needs:  . $HOME/mvenv/bin/activate && export MODAL_CONFIG_PATH=<workspace>/modal.toml && cd <workspace>
Deploy (from the workspace root) with the stage's Modal timeout:
  LW600_APP44=lw600-r44 LW600_T44=<timeout> modal deploy experiments/lw600/run44_probe.py
  python3 experiments/lw600/run44_launch.py check
  python3 experiments/lw600/run44_launch.py spawn qwen27 smoke|run --deployed-timeout N     N must equal the stage's timeout below
  python3 experiments/lw600/run44_launch.py status | fetch | spend | partial <stage>
One smoke call and one production call at most (a name already in run44_calls.txt, or with a saved result, is refused).
Cost: worst case of a call = (Modal timeout + startup timeout 90 s) x $0.095 per container-minute (run39_launch.py's rate; recent runs
billed about $0.09 per minute of container wall time). Cap $2.50 for the whole run: the production call is refused unless (the smoke
call's billed cost from run44_spend.json, or its worst case if no bill is recorded) + the production worst case <= $2.50.
fetch writes results/lw600/run44_parts/qwen27_<stage>.json; spend appends to results/lw600/run44_spend.json (the app lw600-r44, today's and
yesterday's UTC bills, so a run that crosses midnight is counted).
"""
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

APP = os.environ.get("LW600_APP44", "lw600-r44")
PREFIX = "lw600-r44"
FN = "run44"
VOL = "paperA-results"
HERE = Path(__file__).resolve().parent
WS = HERE.parents[1]
CALLS = HERE / "run44_calls.txt"
RES = WS / "results" / "lw600" / "run44_parts"
SPEND = WS / "results" / "lw600" / "run44_spend.json"
RUN20B = WS / "results" / "lw600" / "run20_parts" / "qwen27_run_B.json"
KEEP = HERE / "data" / "run15_keep_items.json"
MODAL_TIMEOUT = {"smoke": 360, "run": 1230}
LIMITS = {"smoke": (200.0, 280.0), "run": (MODAL_TIMEOUT["run"] - 330.0, MODAL_TIMEOUT["run"] - 60.0)}  # t_max, t_hard
STARTUP_TIMEOUT_S = 90
USD_PER_MIN = 0.095
CAP_USD = 2.5
MAX_CALLS = {"smoke": 1, "run": 1}


def logged():
    if not CALLS.exists():
        return []
    return [(p[1], p[2]) for p in (line.split() for line in CALLS.read_text().splitlines()) if len(p) >= 3 and p[0] == "spawned"]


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


def build_cfg(stage: str) -> dict:
    t_max, t_hard = LIMITS[stage]
    b20 = json.loads(RUN20B.read_text())
    keep = json.loads(KEEP.read_text())["keep_items"]
    if keep != b20["items"]["keep_items"]:
        raise SystemExit("keep list differs from Run 20 B's")
    return {"tag": "", "parts": "B", "t_max": t_max, "t_hard": t_hard, "load_kill": 150, "text_parts": ["csub", "crest"], "hard": b20["hard"],
            "keep_items": keep}


def worst_usd(stage: str) -> float:
    return (MODAL_TIMEOUT[stage] + STARTUP_TIMEOUT_S) / 60 * USD_PER_MIN


def smoke_cost():
    """the smoke call's billed cost (last spend check made after the smoke call finished and before any production spawn), else its worst case"""
    if SPEND.exists():
        ch = [c for c in json.loads(SPEND.read_text())["checks"] if c.get("before_production") and float(c.get("run44_usd") or 0) > 0]
        if ch:
            return float(ch[-1]["run44_usd"]), "billed"
    return worst_usd("smoke"), "worst case"


def worst_all():
    s, how = smoke_cost()
    return s + worst_usd("run"), how


def dup_reason(name: str):
    if any(n == name for _, n in logged()):
        return f"{name} was already spawned (see {CALLS.name})"
    model, stage = name.split("/", 1)
    if (RES / f"{model}_{stage}.json").exists():
        return f"{name} already has a saved result"
    n_same = sum(1 for _, n in logged() if n.split("/", 1)[1] == stage)
    if n_same >= MAX_CALLS[stage]:
        return f"the {stage} stage already has {n_same} call(s)"
    return None


def _spawn(model: str, stage: str, deployed: int):
    import modal

    if stage not in LIMITS:
        raise SystemExit(f"stage must be one of {sorted(LIMITS)}")
    if deployed != MODAL_TIMEOUT[stage]:
        raise SystemExit(f"--deployed-timeout {deployed} is not the {stage} timeout {MODAL_TIMEOUT[stage]}; redeploy")
    if stage == "run":
        w, how = worst_all()
        if w > CAP_USD:
            raise SystemExit(f"worst case ${w:.2f} (smoke {how}) is above the ${CAP_USD:.2f} cap")
        if not any(n.endswith("/smoke") for _, n in logged()):
            raise SystemExit("no smoke call recorded")
    name = f"{model}/{stage}"
    why = dup_reason(name)
    if why:
        raise SystemExit(why)
    cfg = build_cfg(stage)
    call = modal.Function.from_name(APP, FN).spawn(model, stage, json.dumps(cfg))
    shown = {k: v for k, v in cfg.items() if k not in ("hard", "keep_items")}
    with open(CALLS, "a") as f:
        f.write(f"spawned {call.object_id} {name} app={APP} fn={FN} modal_timeout={deployed} cfg={json.dumps(shown, separators=(',', ':'))} "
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
            print(f"qwen27/{st}: {dup_reason('qwen27/' + st) or 'not spawned'}; t_max/t_hard {LIMITS[st]}; Modal timeout {MODAL_TIMEOUT[st]} s; worst ${worst_usd(st):.3f}")
        w, how = worst_all()
        print(f"whole run worst case ${w:.3f} (smoke {how}) cap ${CAP_USD:.2f}")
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
            print(f"{fid} {name:14s} {st}{extra}", flush=True)
    elif c == "fetch":
        RES.mkdir(parents=True, exist_ok=True)
        for fid, name in logged():
            model, stage = name.split("/", 1)
            dest = RES / f"{model}_{stage}.json"
            if dest.exists():
                print(f"{name}: already saved")
                continue
            st, res = _state(fid)
            if st == "done" and isinstance(res, dict):
                dest.write_text(json.dumps(res))
                print(f"{name}: saved {dest.name} (wall {res.get('wall_s', 0) / 60:.1f} min)")
            else:
                print(f"{name}: {st}")
    elif c == "partial":
        stage = argv[1] if len(argv) > 1 else "run"
        RES.mkdir(parents=True, exist_ok=True)
        d, err = _vol_get(f"lw600/run44/qwen27/{stage}/results.json")
        if d is None:
            print(f"{stage}: no results file yet ({err})")
            return
        (RES / f"qwen27_{stage}_partial.json").write_text(json.dumps(d))
        print(f"wrote qwen27_{stage}_partial.json: wall {d.get('wall_s', 0) / 60:.1f} min, done {d.get('done')}")
        for line in d.get("log", [])[-12:]:
            print("  " + line[:300])
    elif c == "spend":
        rows = _bill("today") + _bill("yesterday")
        r44 = [x for x in rows if str(x.get("description", "")) == PREFIX]
        tot = sum(float(x["cost"]) for x in r44)
        before = not any(n.endswith("/run") for _, n in logged())
        print(f"Run 44 ({PREFIX}) billed ${tot:.4f} (today + yesterday UTC); before production: {before}")
        hist = json.loads(SPEND.read_text())["checks"] if SPEND.exists() else []
        hist.append({"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "run44_usd": tot, "before_production": before})
        SPEND.write_text(json.dumps({"source": f"modal billing report --for today/yesterday --json, the app {PREFIX}", "checks": hist}, indent=1))
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
