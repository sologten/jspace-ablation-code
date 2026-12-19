"""Launch, poll and fetch Run 20 (experiments/lw600/run20_chatmu.py) on Modal. Stdlib + modal only (runs in the VM's mvenv).

Every command needs:  . $HOME/mvenv/bin/activate && export MODAL_CONFIG_PATH=<workspace>/modal.toml && cd <workspace>
Deploy once (from the workspace root):  LW600_APP20=lw600-r20 modal deploy experiments/lw600/run20_chatmu.py

  python3 experiments/lw600/run20_launch.py spawn qwen27 run --parts B --tag _B [--tmax S] [--thard S] [--arms a,b] [--llk K] [--text-skip]
  python3 experiments/lw600/run20_launch.py status | fetch | spend | others
  python3 experiments/lw600/run20_launch.py partial run_B    the volume's results.json (in progress) -> results/lw600/run20_parts/qwen27_run_B_partial.json
  python3 experiments/lw600/run20_launch.py llk run_B        the LL k that container chose (from the volume), or "none yet"
spawn starts the function server-side (Function.from_name(...).spawn(), survives client disconnects) with Run 9a's hard foils
(run9a_launch.hard_list, as Runs 9d and 19a), Run 5's kept items (experiments/lw600/data/run15_keep_items.json) and the 120 s load
watchdog (load_kill 120), and appends the call id to experiments/lw600/run20_calls.txt at once. A model/stage+tag already in the calls
file is refused. Defaults: parts B t_max 1020 s, t_hard 1140 s; parts C t_max 1680 s, t_hard 1800 s (container time, model load
included; Modal timeout 34 min). others: running containers of other lw600 apps (a second model load at the same moment is slow).
Planned launch (two containers, cap $5): B first; C once B has chosen its LL k (llk run_B), with --llk <k> --text-skip, so both
containers use the same LL and the two model loads do not coincide. Results go to results/lw600/run20_parts/; spend appends to
results/lw600/run20_spend.json.
"""
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

APP = os.environ.get("LW600_APP20", "lw600-r20")
PREFIX = "lw600-r20"
VOL = "paperA-results"
HERE = Path(__file__).resolve().parent
WS = HERE.parents[1]
CALLS = HERE / "run20_calls.txt"
RES = WS / "results" / "lw600" / "run20_parts"
KEEP = HERE / "data" / "run15_keep_items.json"
DEFAULTS = {"B": (1020.0, 1140.0), "C": (1680.0, 1800.0), "BC": (1680.0, 1800.0)}
TEXT_SKIP_C = ["jin|29-59|k10|chat", "jin|29-59|k10|raw", "ll|29-59|chat"]  # = run20_chatmu.TEXT_SKIP_C
sys.path.insert(0, str(HERE))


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


def main(argv) -> None:
    if not argv:
        raise SystemExit(__doc__)
    c = argv[0]
    if c == "spawn":
        import modal

        import run9a_launch

        vals = {_opt(argv, n) for n in ("--tag", "--tmax", "--thard", "--arms", "--parts", "--llk")} - {None}
        model, stage = [a for a in argv[1:] if not a.startswith("--") and a not in vals][:2]
        parts = _opt(argv, "--parts", "BC")
        tag = _opt(argv, "--tag", "")
        if any(n == f"{model}/{stage}{tag}" for _, n in logged()):
            raise SystemExit(f"{model}/{stage}{tag} was already spawned (see {CALLS.name}); use a new --tag")
        h, n = run9a_launch.hard_list(model)
        keep = json.loads(KEEP.read_text())["keep_items"]
        tm, th = DEFAULTS[parts]
        cfg = {"tag": tag, "parts": parts, "t_max": float(_opt(argv, "--tmax", tm)), "t_hard": float(_opt(argv, "--thard", th)), "hard": h,
               "keep_items": keep, "load_kill": 120, "ll_match": "chat"}
        if _opt(argv, "--arms"):
            cfg["arms"] = _opt(argv, "--arms").split(",")
        if _opt(argv, "--llk"):
            cfg["ll_k"] = int(_opt(argv, "--llk"))
        if "--text-skip" in argv:
            cfg["text_skip"] = TEXT_SKIP_C
        call = modal.Function.from_name(APP, "run20").spawn(model, stage, json.dumps(cfg))
        shown = {k: v for k, v in cfg.items() if k not in ("hard", "keep_items")}
        with open(CALLS, "a") as f:
            f.write(f"spawned {call.object_id} {model}/{stage}{tag} app={APP} hard={len(h)} keep={len(keep)} cfg={json.dumps(shown, separators=(',', ':'))} "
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
    elif c in ("partial", "llk"):
        stage_tag = argv[1] if len(argv) > 1 else "run_B"
        model = "qwen27"
        d, err = _vol_get(f"lw600/run20/{model}/{stage_tag}/results.json")
        if d is None:
            if c == "llk":
                print("none yet (no results file)")
                return
            raise SystemExit(f"no results file yet: {err}")
        if c == "llk":
            k = (d.get("ll") or {}).get("k")
            print(k if k is not None and (d.get("ll") or {}).get("grid") is not None else "none yet", flush=True)
            return
        RES.mkdir(parents=True, exist_ok=True)
        dest = RES / f"{model}_{stage_tag}_partial.json"
        dest.write_text(json.dumps(d))
        print(f"wrote {dest.name}: wall {d.get('wall_s', 0)/60:.1f} min, done {d.get('done')}")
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
    elif c == "spend":
        r = subprocess.run(["modal", "billing", "report", "--for", "today", "--json"], capture_output=True, text=True)
        rows = json.loads(r.stdout)
        lw = [x for x in rows if str(x.get("description", "")).startswith("lw600")]
        r20 = [x for x in lw if str(x.get("description", "")).startswith(PREFIX)]
        tot20, totlw = sum(float(x["cost"]) for x in r20), sum(float(x["cost"]) for x in lw)
        print(f"Run 20 ({PREFIX}*) today ${tot20:.2f}; lw600 total today ${totlw:.2f}")
        dest = RES.parent / "run20_spend.json"
        hist = json.loads(dest.read_text())["checks"] if dest.exists() else []
        hist.append({"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "run20_usd": tot20, "lw600_today_usd": totlw})
        dest.write_text(json.dumps({"source": f"modal billing report --for today --json (UTC day), apps starting with {PREFIX}", "checks": hist}, indent=1))
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
