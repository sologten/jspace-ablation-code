"""Launch, poll and fetch Run 14b (experiments/lw600/run14b_meta.py) on Modal. Stdlib + modal only (runs in the VM's mvenv).

Every command needs:  . $HOME/mvenv/bin/activate && export MODAL_CONFIG_PATH=<workspace>/modal.toml
Deploy once (from the workspace root):  LW600_APP14B=lw600-meta14b modal deploy experiments/lw600/run14b_meta.py

  python3 experiments/lw600/run14b_launch.py spawn <model> smoke|run [--tag _x] [--tmax 960] [--arms clean,jin|29-59,...]
  python3 experiments/lw600/run14b_launch.py status | fetch | spend
spawn starts the function server-side (Function.from_name(...).spawn(), survives client disconnects); the k_d of Run 15's side file
(results/lw600/run15_dis_calibration.json, k 10) is passed for every band it covers.
Calls are logged to experiments/lw600/run14b_calls.txt; results go to results/lw600/run14b_parts/; spend appends to
results/lw600/run14b_spend.json.
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

APP = os.environ.get("LW600_APP14B", "lw600-meta14b")
PREFIX = "lw600-meta14b"
HERE = Path(__file__).resolve().parent
WS = HERE.parents[1]
CALLS = HERE / "run14b_calls.txt"
RES = WS / "results" / "lw600" / "run14b_parts"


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

        vals = {_opt(argv, n) for n in ("--tag", "--tmax", "--arms")} - {None}
        model, stage = [a for a in argv[1:] if not a.startswith("--") and a not in vals][:2]
        cfg = {"tag": _opt(argv, "--tag", ""), "t_max": float(_opt(argv, "--tmax", 960))}
        p15 = WS / "results" / "lw600" / "run15_dis_calibration.json"
        if p15.exists():
            kd = {}
            for name, v in json.loads(p15.read_text()).get("kd", {}).items():
                parts = name.split("|")
                if len(parts) == 3 and parts[0] == "dis" and parts[2] == "k10":
                    kd[parts[1]] = int(v)
            if kd:
                cfg["kd"], cfg["kd_source"] = kd, "results/lw600/run15_dis_calibration.json"
        if _opt(argv, "--arms"):
            cfg["arms"] = _opt(argv, "--arms").split(",")
        call = modal.Function.from_name(APP, "run14b").spawn(model, stage, json.dumps(cfg))
        with open(CALLS, "a") as f:
            f.write(f"spawned {call.object_id} {model}/{stage}{cfg['tag']} app={APP} cfg={json.dumps(cfg, separators=(',', ':'))} "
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
        r9 = [x for x in lw if str(x.get("description", "")).startswith(PREFIX)]
        tot9, totlw = sum(float(x["cost"]) for x in r9), sum(float(x["cost"]) for x in lw)
        print(f"Run 14b ({PREFIX}*) today ${tot9:.2f}; lw600 total today ${totlw:.2f}")
        dest = RES.parent / "run14b_spend.json"
        hist = json.loads(dest.read_text())["checks"] if dest.exists() else []
        hist.append({"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "run14b_usd": tot9, "lw600_today_usd": totlw})
        dest.write_text(json.dumps({"source": f"modal billing report --for today --json (UTC day), apps starting with {PREFIX}", "checks": hist}, indent=1))
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
