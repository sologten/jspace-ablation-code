"""Launch, poll and fetch Run 52c (experiments/lw600/run52c_probe.py: Run 52b's code on the conditions 52b did not complete; addenda 1 and 2). App lw600-r52c, functions
run52c_qwen / run52c_gemma, one production call per model, no smoke. Commands (after . $HOME/mvenv/bin/activate, MODAL_CONFIG_PATH, cd workspace):
  check | arith <model> | spawn <model> | status | fetch | partial <model> run_r52c | spend [--for today] | others
Guards: Qwen timeout 2110 s, Gemma 600 s; t_max = timeout - 100, t_hard = timeout - 40. Worst case both $4.575 (cap $4.60). fetch writes results/lw600/run52c_parts/<model>_run_r52c.json.
"""
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

APP = os.environ.get("LW600_APP52C", "lw600-r52c")
PREFIX = "lw600-r52c"
FNS = {"qwen27": "run52c_qwen", "gemma27": "run52c_gemma"}
MODELS = ("qwen27", "gemma27")
VOL = "paperA-results"
HERE = Path(__file__).resolve().parent
WS = HERE.parents[1]
CALLS = HERE / "run52c_calls.txt"
RES = WS / "results" / "lw600" / "run52c_parts"
MODAL_TIMEOUT_S = {"qwen27": 2110, "gemma27": 600}  # same numbers as run52c_probe.py
LIMITS = {m: (t - 100.0, t - 40.0) for m, t in MODAL_TIMEOUT_S.items()}  # t_max (no new condition after), t_hard (a started one stops between batches)
STARTUP_TIMEOUT_S = 90
USD_PER_MIN = 0.095
CAP_RUN = 4.6


def lines():
    return CALLS.read_text().splitlines() if CALLS.exists() else []


def logged():
    return [(p[1], p[2]) for p in (ln.split() for ln in lines()) if len(p) >= 3 and p[0] == "spawned"]


def worst_call(model: str) -> float:
    return (MODAL_TIMEOUT_S[model] + STARTUP_TIMEOUT_S) / 60 * USD_PER_MIN


def arith_text(model: str):
    tot = sum(worst_call(m) for m in MODELS)
    ok = tot <= CAP_RUN + 1e-9
    return (f"arith2 {model} final arithmetic with the guards: rate ${USD_PER_MIN} per container-minute; Modal timeouts Qwen {MODAL_TIMEOUT_S['qwen27']} s, Gemma {MODAL_TIMEOUT_S['gemma27']} s "
            f"(t_max = timeout - 100 s, t_hard = timeout - 40 s: the container saves partial results before the timeout), plus {STARTUP_TIMEOUT_S} s start-up each: Qwen "
            f"{(MODAL_TIMEOUT_S['qwen27'] + 90) / 60:.3f} min = ${worst_call('qwen27'):.3f}, Gemma {(MODAL_TIMEOUT_S['gemma27'] + 90) / 60:.3f} min = ${worst_call('gemma27'):.3f}; "
            f"both ${tot:.3f}; cap ${CAP_RUN:.2f}: {'WITHIN CAP' if ok else 'ABOVE CAP'}"), ok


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


def build_cfg(model: str) -> dict:
    t_max, t_hard = LIMITS[model]
    return {"tag": "_r52c", "t_max": t_max, "t_hard": t_hard, "load_kill": 150}


def refuse(model: str, stage: str = "run"):
    if model not in MODELS:
        return f"model must be one of {MODELS}"
    if any(n.startswith(model + "/") for _, n in logged()):
        return f"{model} already has a call in {CALLS.name}: no further spawn (one production call per model, no smoke)"
    if (RES / f"{model}_run_r52c.json").exists():
        return f"{model}/run_r52c already has a saved result"
    L = lines()
    if not any(ln.startswith(f"arith2 {model} ") and "WITHIN CAP" in ln for ln in L):
        return f"write the final arithmetic for {model} first (arith {model}, WITHIN CAP)"
    return None


def _spawn(model: str):
    import modal

    why = refuse(model)
    if why:
        raise SystemExit(why)
    cfg = build_cfg(model)
    name = f"{model}/run{cfg['tag']}"
    fn = FNS[model]
    call = modal.Function.from_name(APP, fn).spawn(model, "run", json.dumps(cfg))
    with open(CALLS, "a") as f:
        f.write(f"spawned {call.object_id} {name} app={APP} fn={fn} timeout={MODAL_TIMEOUT_S[model]} cfg={json.dumps(cfg, separators=(',', ':'))} "
                f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}\n")
    print(lines()[-1], flush=True)


def _json_tail(s: str):
    i = s.find("[")
    return json.loads(s[i:]) if i >= 0 else []


def main(argv) -> None:
    if not argv:
        raise SystemExit(__doc__)
    c = argv[0]
    if c == "check":
        print(f"calls file {CALLS.name}: {logged() or 'no Run 52c call yet'}")
        for m in MODELS:
            print(f"{m}: {refuse(m) or 'may be spawned'}; cfg {build_cfg(m)}; timeout {MODAL_TIMEOUT_S[m]} s, worst ${worst_call(m):.3f}")
    elif c == "arith":
        model = argv[1]
        if model not in MODELS:
            raise SystemExit("model?")
        text, ok = arith_text(model)
        with open(CALLS, "a") as f:
            f.write(text + f" {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}\n")
        print(lines()[-1])
        if not ok:
            raise SystemExit("above the cap: stop and report")
    elif c == "spawn":
        _spawn(argv[1])
    elif c == "status":
        for fid, name in logged():
            st, res = _state(fid)
            extra = ""
            if isinstance(res, dict):
                extra = (f" wall {res.get('wall_s', 0) / 60:.1f} min, usd_est {res.get('usd_est', 0):.2f}, skipped {len(res.get('skipped', []))}, errors "
                         f"{len(res.get('errors') or {})}, conds {len(res.get('conds') or {})}")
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
        model, stage_tag = argv[1], argv[2]
        RES.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory() as td:
            dst = Path(td) / "f.json"
            r = subprocess.run(["modal", "volume", "get", "--force", VOL, f"lw600/run34/{model}/{stage_tag}/results.json", str(dst)], capture_output=True, text=True)
            if r.returncode != 0 or not dst.exists():
                print(f"no results file yet: {(r.stderr or r.stdout)[-300:]}")
                return
            d = json.loads(dst.read_text())
        dest = RES / f"{model}_{stage_tag}_partial.json"
        dest.write_text(json.dumps(d))
        print(f"wrote {dest.name}: wall {d.get('wall_s', 0) / 60:.1f} min, done {d.get('done')}")
        for ln in d.get("log", [])[-14:]:
            print("  " + ln[:300])
    elif c == "others":
        apps = _json_tail(subprocess.run(["modal", "app", "list", "--json"], capture_output=True, text=True).stdout)
        busy = [a for a in apps if str(a.get("description", "")).startswith("lw600") and str(a.get("tasks", "0")) not in ("0", "")]
        print("lw600 apps with running containers:", [(a["description"], a["tasks"]) for a in busy] or "none")
    elif c == "spend":
        periods = [x.strip() for x in str(_opt(argv, "--for", "yesterday,today")).split(",") if x.strip()]
        tot, per = 0.0, {}
        hourly = []
        for pd in periods:
            r = subprocess.run(["modal", "billing", "report", "--for", pd, "--resolution", "h", "--json"], capture_output=True, text=True)
            try:
                rows = json.loads(r.stdout)
            except Exception:  # noqa: BLE001
                print(f"billing report {pd}: {(r.stderr or r.stdout)[-300:]}")
                continue
            mine = [x for x in rows if str(x.get("description", "")) == PREFIX]
            a_ = sum(float(x["cost"]) for x in mine)
            per[pd] = a_
            tot += a_
            hourly += [{k: x.get(k) for k in ("interval_start", "interval", "start", "cost") if k in x} for x in mine]
        print(f"Run 52c ({PREFIX}) {periods} ${tot:.2f}; by period {per}; hourly {hourly}")
        dest = RES.parent / "run52c_spend.json"
        hist = json.loads(dest.read_text())["checks"] if dest.exists() else []
        hist.append({"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "periods": periods, "run52c_usd": tot, "by_period": per, "hourly": hourly})
        dest.write_text(json.dumps({"source": f"modal billing report --for <period> --resolution h --json, the app {PREFIX}", "checks": hist}, indent=1))
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
