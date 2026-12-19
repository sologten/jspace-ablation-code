"""Launch, poll and fetch Run 21 (experiments/lw600/run21_chain.py) on Modal. Stdlib + modal only (runs in the VM's mvenv).

Every command needs:  . $HOME/mvenv/bin/activate && export MODAL_CONFIG_PATH=<workspace>/modal.toml
Deploy once (from the workspace root):  LW600_APP21=lw600-r21 modal deploy experiments/lw600/run21_chain.py

  python3 experiments/lw600/run21_launch.py spawn <model> smoke|run [--tag _x] [--tmax 840] [--thard 960] [--llk K --llsrc TEXT]
                                            [--kdm KD --kdmsrc TEXT | --kdtargetsub F [--kdtarget F] --kdtargetsrc TEXT]
                                            [--mupath /results/...] [--flips arm1,arm2] [--arms clean,jin|29-59|k10|chat,...]
  --llk: Run 20's LL k (matched to J chat's flip); --kdm: a matched k_d for the 24-49 random reset; --kdtargetsub: J 24-49 chat's
  chat-text subset flip from Run 20, so the k_d search here skips measuring it
  python3 experiments/lw600/run21_launch.py status | fetch | partial [stage] | spend
spawn starts the function server-side (Function.from_name(...).spawn(), survives client disconnects) and refuses a model/stage/tag that
is already in experiments/lw600/run21_calls.txt (never spawn twice). The call id is written there as soon as spawn returns. Results go to
results/lw600/run21_parts/; spend appends to results/lw600/run21_spend.json. cfg load_kill 120 (Run 19a2's model-load watchdog).
"""
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

APP = os.environ.get("LW600_APP21", "lw600-r21")
PREFIX = "lw600-r21"
VOL = "paperA-results"
HERE = Path(__file__).resolve().parent
WS = HERE.parents[1]
CALLS = HERE / "run21_calls.txt"
RES = WS / "results" / "lw600" / "run21_parts"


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


OPTS = ("--tag", "--tmax", "--thard", "--llk", "--llsrc", "--mupath", "--flips", "--arms", "--kdm", "--kdmsrc", "--kdtarget", "--kdtargetsub", "--kdtargetsrc")


def main(argv) -> None:
    if not argv:
        raise SystemExit(__doc__)
    c = argv[0]
    if c == "spawn":
        import modal

        vals = {_opt(argv, n) for n in OPTS} - {None}
        model, stage = [a for a in argv[1:] if not a.startswith("--") and a not in vals][:2]
        tag = _opt(argv, "--tag", "")
        if any(name == f"{model}/{stage}{tag}" for _, name in logged()):
            raise SystemExit(f"{model}/{stage}{tag} was already spawned (see {CALLS.name}); use a new --tag")
        tmax = float(_opt(argv, "--tmax", 840))
        cfg = {"tag": tag, "t_max": tmax, "t_hard": float(_opt(argv, "--thard", tmax + 120)), "load_kill": 120}
        if _opt(argv, "--llk") is not None:
            cfg["ll_k"] = int(_opt(argv, "--llk"))
            cfg["ll_source"] = _opt(argv, "--llsrc", "cfg")
        if _opt(argv, "--kdm") is not None:
            cfg["kd_m"] = int(_opt(argv, "--kdm"))
            cfg["kd_m_source"] = _opt(argv, "--kdmsrc", "cfg")
        if _opt(argv, "--kdtargetsub") is not None:
            cfg["kd_target_sub_flip"] = float(_opt(argv, "--kdtargetsub"))
            cfg["kd_target_flip"] = float(_opt(argv, "--kdtarget")) if _opt(argv, "--kdtarget") is not None else None
            cfg["kd_target_source"] = _opt(argv, "--kdtargetsrc", "cfg")
        if _opt(argv, "--mupath"):
            cfg["chat_mu_path"] = _opt(argv, "--mupath")
        if _opt(argv, "--flips"):
            cfg["flip_arms"] = _opt(argv, "--flips").split(",")
        if _opt(argv, "--arms"):
            cfg["arms"] = _opt(argv, "--arms").split(",")
        call = modal.Function.from_name(APP, "run21").spawn(model, stage, json.dumps(cfg))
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
    elif c == "partial":
        stage = argv[1] if len(argv) > 1 else "run"
        model = "qwen27"
        d, err = _vol_get(f"lw600/run21/{model}/{stage}/results.json")
        if d is None:
            raise SystemExit(f"no results file yet: {err}")
        RES.mkdir(parents=True, exist_ok=True)
        dest = RES / f"{model}_{stage}_partial.json"
        dest.write_text(json.dumps(d))
        print(f"wrote {dest.name}: wall {d.get('wall_s', 0)/60:.1f} min, done {d.get('done')}")
        for line in d.get("log", [])[-12:]:
            print("  " + line[:260])
    elif c == "spend":
        r = subprocess.run(["modal", "billing", "report", "--for", "today", "--json"], capture_output=True, text=True)
        rows = json.loads(r.stdout)
        lw = [x for x in rows if str(x.get("description", "")).startswith("lw600")]
        r21 = [x for x in lw if str(x.get("description", "")).startswith(PREFIX)]
        tot21, totlw = sum(float(x["cost"]) for x in r21), sum(float(x["cost"]) for x in lw)
        print(f"Run 21 ({PREFIX}*) today ${tot21:.2f}; lw600 total today ${totlw:.2f}")
        dest = RES.parent / "run21_spend.json"
        hist = json.loads(dest.read_text())["checks"] if dest.exists() else []
        hist.append({"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "run21_usd": tot21, "lw600_today_usd": totlw})
        dest.write_text(json.dumps({"source": f"modal billing report --for today --json (UTC day), apps starting with {PREFIX}", "checks": hist}, indent=1))
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
