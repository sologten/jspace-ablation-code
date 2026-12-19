"""Launch, poll and fetch Run 16 (experiments/lw600/run16_mhanomia.py) on Modal. Stdlib + modal only (runs in the VM's mvenv).

Every command needs:  . $HOME/mvenv/bin/activate && export MODAL_CONFIG_PATH=<workspace>/modal.toml
Deploy once (from the workspace root):  LW600_APP16=lw600-mhanomia modal deploy experiments/lw600/run16_mhanomia.py

  python3 experiments/lw600/run16_launch.py spawn <model> smoke|run [--tag _x] [--tmax 2700] [--thard 3300] [--arms clean,jin|29-59,...]
  python3 experiments/lw600/run16_launch.py status | fetch | spend
spawn starts the function server-side (Function.from_name(...).spawn(), survives client disconnects). Calls are logged to
experiments/lw600/run16_calls.txt; results go to results/lw600/run16_parts/; spend appends to results/lw600/run16_spend.json.
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

APP = os.environ.get("LW600_APP16", "lw600-mhanomia")
PREFIX = "lw600-mhanomia"
HERE = Path(__file__).resolve().parent
WS = HERE.parents[1]
CALLS = HERE / "run16_calls.txt"
RES = WS / "results" / "lw600" / "run16_parts"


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


def main(argv) -> None:
    if not argv:
        raise SystemExit(__doc__)
    c = argv[0]
    if c == "spawn":
        import modal

        vals = {_opt(argv, n) for n in ("--tag", "--tmax", "--thard", "--arms")} - {None}
        model, stage = [a for a in argv[1:] if not a.startswith("--") and a not in vals][:2]
        tag = _opt(argv, "--tag", "")
        if any(name == f"{model}/{stage}{tag}" for _, name in logged()):
            raise SystemExit(f"{model}/{stage}{tag} was already spawned (see {CALLS.name}); use a new --tag")
        tmax = float(_opt(argv, "--tmax", 2700))
        cfg = {"tag": tag, "t_max": tmax, "t_hard": float(_opt(argv, "--thard", tmax + 600))}
        if _opt(argv, "--arms"):
            cfg["arms"] = _opt(argv, "--arms").split(",")
        call = modal.Function.from_name(APP, "run16").spawn(model, stage, json.dumps(cfg))
        with open(CALLS, "a") as f:
            f.write(f"spawned {call.object_id} {model}/{stage}{tag} app={APP} cfg={json.dumps(cfg, separators=(',', ':'))} "
                    f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}\n")
        print(CALLS.read_text().splitlines()[-1])
    elif c == "status":
        for fid, name in logged():
            st, res = _state(fid)
            extra = f" wall {res.get('wall_s', 0)/60:.1f} min usd_est {res.get('usd_est', 0):.2f} skipped {len(res.get('skipped', []))}" if isinstance(res, dict) else ""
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
                print(f"{fid} {name}: saved {dest.name} (wall {res.get('wall_s', 0)/60:.1f} min, usd_est {res.get('usd_est', 0):.2f})")
            else:
                print(f"{fid} {name}: {st}")
    elif c == "spend":
        r = subprocess.run(["modal", "billing", "report", "--for", "today", "--json"], capture_output=True, text=True)
        rows = json.loads(r.stdout)
        lw = [x for x in rows if str(x.get("description", "")).startswith("lw600")]
        r16 = [x for x in lw if str(x.get("description", "")).startswith(PREFIX)]
        tot16, totlw = sum(float(x["cost"]) for x in r16), sum(float(x["cost"]) for x in lw)
        print(f"Run 16 ({PREFIX}*) today ${tot16:.2f}; lw600 total today ${totlw:.2f}")
        dest = RES.parent / "run16_spend.json"
        hist = json.loads(dest.read_text())["checks"] if dest.exists() else []
        hist.append({"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "run16_usd": tot16, "lw600_today_usd": totlw})
        dest.write_text(json.dumps({"source": f"modal billing report --for today --json (UTC day), apps starting with {PREFIX}", "checks": hist}, indent=1))
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
