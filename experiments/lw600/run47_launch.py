"""Launch, poll and fetch Run 47 (experiments/lw600/run47_probe.py) on Modal. Stdlib + modal only (runs in the VM's mvenv). Run 45's launcher
(run45_launch.py) with Run 47's app, function, calls file, results folder, model gemma27 and limits; stages smoke (2 items per category,
run45_probe.smoke_ids) and run (all 77 items).

Every command needs:  . $HOME/mvenv/bin/activate && export MODAL_CONFIG_PATH=<workspace>/modal.toml && cd <workspace>
Deploy (from the workspace root), the Modal timeout set per stage:
  smoke:  LW600_APP47=lw600-r47 LW600_TIMEOUT47=420 modal deploy experiments/lw600/run47_probe.py
  run:    LW600_APP47=lw600-r47 LW600_TIMEOUT47=1680 modal deploy experiments/lw600/run47_probe.py

  python3 experiments/lw600/run47_launch.py check                        no Modal call: what is spawned and saved, the worst cases
  python3 experiments/lw600/run47_launch.py spawn gemma27 smoke|run --deployed-timeout N [--tag _x]   N must equal the stage's deploy timeout
  python3 experiments/lw600/run47_launch.py status | fetch | spend [--for yesterday,today] | others
  python3 experiments/lw600/run47_launch.py partial smoke|run         the volume's results file (in progress) -> results/lw600/run47_parts/
spawn starts the function server-side once; a name already in experiments/lw600/run47_calls.txt, or with a saved result, is refused. At most one
smoke and one production call.
Limits: run t_max 1440 s, t_hard 1520 s, Modal timeout 1680 s; smoke t_max 300 s, t_hard 350 s, Modal timeout 420 s; startup timeout 90 s; 150 s
load watchdog (load_kill 150). Worst case ($0.095 per container-minute on Modal timeout + startup timeout): run (1680 + 90) s = $2.8025,
smoke (420 + 90) s = $0.8075, $3.61 for the two, under the $4.00 cap.
fetch writes results/lw600/run47_parts/gemma27_<stage><tag>.json; spend appends to results/lw600/run47_spend.json (the app lw600-r47 exactly;
spend sums the UTC days given with --for, so a run across UTC midnight is counted with --for yesterday,today);
analysis: /usr/bin/python3 experiments/lw600/run47_analyze.py run
"""
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

APP = os.environ.get("LW600_APP47", "lw600-r47")
PREFIX = "lw600-r47"
FN = "run47"
VOL = "paperA-results"
HERE = Path(__file__).resolve().parent
WS = HERE.parents[1]
CALLS = HERE / "run47_calls.txt"
RES = WS / "results" / "lw600" / "run47_parts"
LIMITS = {"run": (1440.0, 1520.0), "smoke": (300.0, 350.0)}  # t_max, t_hard
MODAL_TIMEOUT = {"run": 1680, "smoke": 420}  # set at deploy (LW600_TIMEOUT47)
STARTUP_TIMEOUT_S = 90
USD_PER_MIN = 0.095
CAP_USD = 4.0
MAX_CALLS = {"run": 1, "smoke": 1}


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


def _json_tail(s: str):
    i = s.find("[")
    return json.loads(s[i:]) if i >= 0 else []


def build_cfg(stage: str, tag: str) -> dict:
    t_max, t_hard = LIMITS[stage]
    return {"tag": tag, "t_max": t_max, "t_hard": t_hard, "load_kill": 150}


def worst_usd(stage: str) -> float:
    return (MODAL_TIMEOUT[stage] + STARTUP_TIMEOUT_S) / 60 * USD_PER_MIN


def worst_all() -> float:
    return sum(worst_usd(st) * n for st, n in MAX_CALLS.items())


def dup_reason(name: str):
    """why name must not be spawned (already in the calls file, its result already saved, or its stage's call budget used), or None"""
    if any(n == name for _, n in logged()):
        return f"{name} was already spawned (see {CALLS.name}); use a new --tag"
    model, stage_tag = name.split("/", 1)
    if (RES / f"{model}_{stage_tag}.json").exists():
        return f"{name} already has a saved result ({RES.name}/{model}_{stage_tag}.json)"
    stage = "smoke" if stage_tag.startswith("smoke") else "run"
    n_same = sum(1 for _, n in logged() if n.split("/", 1)[1].startswith(stage))
    if n_same >= MAX_CALLS[stage]:
        return f"the {stage} stage already has {n_same} call(s) in {CALLS.name} (at most {MAX_CALLS[stage]})"
    return None


def _spawn(model: str, stage: str, tag: str, deployed: int):
    import modal

    if stage not in LIMITS:
        raise SystemExit(f"stage must be one of {sorted(LIMITS)}")
    if worst_all() > CAP_USD:
        raise SystemExit(f"worst case ${worst_all():.2f} is above the ${CAP_USD:.2f} cap")
    if deployed != MODAL_TIMEOUT[stage]:
        raise SystemExit(f"--deployed-timeout {deployed} is not the {stage} deploy timeout {MODAL_TIMEOUT[stage]}; redeploy with LW600_TIMEOUT47={MODAL_TIMEOUT[stage]}")
    cfg = build_cfg(stage, tag)
    name = f"{model}/{stage}{cfg['tag']}"
    why = dup_reason(name)
    if why:
        raise SystemExit(why)
    call = modal.Function.from_name(APP, FN).spawn(model, stage, json.dumps(cfg))
    with open(CALLS, "a") as f:
        f.write(f"spawned {call.object_id} {name} app={APP} fn={FN} modal_timeout={deployed} cfg={json.dumps(cfg, separators=(',', ':'))} "
                f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}\n")
    print(CALLS.read_text().splitlines()[-1], flush=True)
    return name


def main(argv) -> None:
    if not argv:
        raise SystemExit(__doc__)
    c = argv[0]
    if c == "check":
        print(f"calls file {CALLS.name}: {logged() or 'no Run 47 call yet'}")
        print(f"saved results in {RES}: {sorted(p.name for p in RES.glob('*.json')) if RES.exists() else 'none'}")
        for st in ("smoke", "run"):
            print(f"gemma27/{st}: {dup_reason('gemma27/' + st) or 'not spawned, no saved result'}; cfg {build_cfg(st, '')}")
        print(f"worst case smoke ${worst_usd('smoke'):.3f}, run ${worst_usd('run'):.3f}, both ${worst_all():.3f} (cap ${CAP_USD:.2f})")
    elif c == "spawn":
        vals = {_opt(argv, n) for n in ("--tag", "--deployed-timeout")} - {None}
        model, stage = [a for a in argv[1:] if not a.startswith("--") and a not in vals][:2]
        _spawn(model, stage, _opt(argv, "--tag", ""), int(_opt(argv, "--deployed-timeout", "0")))
    elif c == "status":
        for fid, name in logged():
            st, res = _state(fid)
            extra = ""
            if isinstance(res, dict):
                extra = (f" wall {res.get('wall_s', 0) / 60:.1f} min, usd_est {res.get('usd_est', 0):.2f}, skipped {len(res.get('skipped', []))}, errors "
                         f"{len(res.get('errors') or {})}, kept (any reader) {len(res.get('kept') or [])}")
            print(f"{fid} {name:20s} {st}{extra}", flush=True)
    elif c == "fetch":
        RES.mkdir(parents=True, exist_ok=True)
        for fid, name in logged():
            model, stage_tag = name.split("/", 1)
            dest = RES / f"{model}_{stage_tag}.json"
            if dest.exists():
                print(f"{fid} {name}: already saved {dest.name}")
                continue
            st, res = _state(fid)
            if st == "done" and isinstance(res, dict):
                dest.write_text(json.dumps(res))
                print(f"{fid} {name}: saved {dest.name} (wall {res.get('wall_s', 0) / 60:.1f} min, usd_est {res.get('usd_est', 0):.2f})")
            else:
                print(f"{fid} {name}: {st}")
    elif c == "partial":
        stage_tag = argv[1] if len(argv) > 1 else "run"
        model = "gemma27"
        RES.mkdir(parents=True, exist_ok=True)
        d, err = _vol_get(f"lw600/run47/{model}/{stage_tag}/results.json")
        if d is None:
            print(f"{stage_tag}: no results file yet ({err})")
            return
        dest = RES / f"{model}_{stage_tag}_partial.json"
        dest.write_text(json.dumps(d))
        print(f"wrote {dest.name}: wall {d.get('wall_s', 0) / 60:.1f} min, done {d.get('done')}")
        for line in d.get("log", [])[-14:]:
            print("  " + line[:300])
    elif c == "others":
        apps = _json_tail(subprocess.run(["modal", "app", "list", "--json"], capture_output=True, text=True).stdout)
        names = {a["app_id"]: a["description"] for a in apps}
        busy = [a for a in apps if str(a.get("description", "")).startswith("lw600") and str(a.get("tasks", "0")) not in ("0", "")]
        print("lw600 apps with running containers:", [(a["description"], a["tasks"]) for a in busy] or "none")
        cons = _json_tail(subprocess.run(["modal", "container", "list", "--json"], capture_output=True, text=True).stdout)
        for x in cons:
            aid = x.get("App ID") or x.get("app_id")
            print("  container", {k: v for k, v in x.items() if k in ("Container ID", "App ID", "App Name", "Start Time", "Start time", "start_time")},
                  names.get(aid, ""))
        if not cons:
            print("  no running containers")
    elif c == "spend":
        # periods: comma-separated modal billing --for values (default today); the run may straddle UTC midnight, so "yesterday,today"
        periods = [x.strip() for x in str(_opt(argv, "--for", "today")).split(",") if x.strip()]
        tot, totlw, per = 0.0, 0.0, {}
        for pd in periods:
            r = subprocess.run(["modal", "billing", "report", "--for", pd, "--json"], capture_output=True, text=True)
            rows = json.loads(r.stdout)
            lw = [x for x in rows if str(x.get("description", "")).startswith("lw600")]
            r47 = [x for x in lw if str(x.get("description", "")) == PREFIX]  # exactly this app
            a_, b_ = sum(float(x["cost"]) for x in r47), sum(float(x["cost"]) for x in lw)
            per[pd] = {"run47_usd": a_, "lw600_usd": b_}
            tot, totlw = tot + a_, totlw + b_
        print(f"Run 47 ({PREFIX}) {periods} ${tot:.2f}; lw600 total ${totlw:.2f}; {per}")
        dest = RES.parent / "run47_spend.json"
        hist = json.loads(dest.read_text())["checks"] if dest.exists() else []
        hist.append({"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "periods": periods, "run47_usd": tot, "lw600_usd": totlw, "by_period": per})
        dest.write_text(json.dumps({"source": f"modal billing report --for <period> --json (UTC days), the app {PREFIX}", "checks": hist}, indent=1))
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
