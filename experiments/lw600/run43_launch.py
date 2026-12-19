"""Launch, poll and fetch Run 43 (experiments/lw600/run43_probe.py) on Modal. Stdlib + modal only (runs in the VM's mvenv). Run 37's launcher
with Run 43's app, function, calls file, results folder and limits; stages smoke (cfg smoke_ids, default run43_probe.SMOKE_IDS: 2 items) and run
(all 77 items).

Every command needs:  . $HOME/mvenv/bin/activate && export MODAL_CONFIG_PATH=<workspace>/modal.toml && cd <workspace>
Deploy (from the workspace root), the Modal timeout set per stage:
  smoke:  LW600_APP43=lw600-r43 LW600_TIMEOUT43=540 modal deploy experiments/lw600/run43_probe.py
  run:    LW600_APP43=lw600-r43 LW600_TIMEOUT43=2340 modal deploy experiments/lw600/run43_probe.py

  python3 experiments/lw600/run43_launch.py check                        no Modal call: what is spawned and saved, the worst cases
  python3 experiments/lw600/run43_launch.py spawn qwen27 smoke|run --deployed-timeout N [--tag _x]   N must equal the stage's deploy timeout
  python3 experiments/lw600/run43_launch.py status | fetch | spend | others
  python3 experiments/lw600/run43_launch.py partial smoke|run         the volume's results file (in progress) -> results/lw600/run43_parts/
spawn starts the function server-side once; a name already in experiments/lw600/run43_calls.txt, or with a saved result, is refused. At most one
smoke and one production call.
Limits: run t_max 2160 s, t_hard 2240 s, Modal timeout 2340 s; smoke t_max 400 s, t_hard 450 s, Modal timeout 540 s; startup timeout 90 s; 120 s
load watchdog (load_kill 120). Worst case (the way run29b_launch.py computes it, $0.095 per container-minute, above the $0.090-0.093 per wall
minute of Runs 35, 36 and 39): run (2340 + 90) s = $3.85, smoke (540 + 90) s = $1.00, $4.85 for the two, under the $5.00 cap.
fetch writes results/lw600/run43_parts/qwen27_<stage><tag>.json; spend appends to results/lw600/run43_spend.json (the app lw600-r43 exactly);
analysis: /usr/bin/python3 experiments/lw600/run43_analyze.py run
"""
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

APP = os.environ.get("LW600_APP43", "lw600-r43")
PREFIX = "lw600-r43"
FN = "run43"
VOL = "paperA-results"
HERE = Path(__file__).resolve().parent
WS = HERE.parents[1]
CALLS = HERE / "run43_calls.txt"
RES = WS / "results" / "lw600" / "run43_parts"
LIMITS = {"run": (2160.0, 2240.0), "smoke": (400.0, 450.0)}  # t_max, t_hard
MODAL_TIMEOUT = {"run": 2340, "smoke": 540}  # set at deploy (LW600_TIMEOUT43)
STARTUP_TIMEOUT_S = 90
USD_PER_MIN = 0.095
CAP_USD = 5.0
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
    return {"tag": tag, "t_max": t_max, "t_hard": t_hard, "load_kill": 120}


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
        raise SystemExit(f"--deployed-timeout {deployed} is not the {stage} deploy timeout {MODAL_TIMEOUT[stage]}; redeploy with LW600_TIMEOUT43={MODAL_TIMEOUT[stage]}")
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
        print(f"calls file {CALLS.name}: {logged() or 'no Run 43 call yet'}")
        print(f"saved results in {RES}: {sorted(p.name for p in RES.glob('*.json')) if RES.exists() else 'none'}")
        for st in ("smoke", "run"):
            print(f"qwen27/{st}: {dup_reason('qwen27/' + st) or 'not spawned, no saved result'}; cfg {build_cfg(st, '')}")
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
        model = "qwen27"
        RES.mkdir(parents=True, exist_ok=True)
        d, err = _vol_get(f"lw600/run43/{model}/{stage_tag}/results.json")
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
        r = subprocess.run(["modal", "billing", "report", "--for", "today", "--json"], capture_output=True, text=True)
        rows = json.loads(r.stdout)
        lw = [x for x in rows if str(x.get("description", "")).startswith("lw600")]
        r43 = [x for x in lw if str(x.get("description", "")) == PREFIX]  # exactly this app
        tot, totlw = sum(float(x["cost"]) for x in r43), sum(float(x["cost"]) for x in lw)
        print(f"Run 43 ({PREFIX}) today ${tot:.2f}; lw600 total today ${totlw:.2f}")
        dest = RES.parent / "run43_spend.json"
        hist = json.loads(dest.read_text())["checks"] if dest.exists() else []
        hist.append({"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "run43_usd": tot, "lw600_today_usd": totlw})
        dest.write_text(json.dumps({"source": f"modal billing report --for today --json (UTC day), the app {PREFIX}", "checks": hist}, indent=1))
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
