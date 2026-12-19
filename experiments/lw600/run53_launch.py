"""Launch, poll and fetch Run 53 (experiments/lw600/run53_probe.py) on Modal. Stdlib + modal only (runs in the VM's mvenv). Run 52's launcher with
Run 53's app (one app lw600-r53 for both models), functions (run53_smoke, run53), calls file, results folder and limits, per model.

Every command needs:  . $HOME/mvenv/bin/activate && export MODAL_CONFIG_PATH=<workspace>/modal.toml && cd <workspace>
Deploy once (from the workspace root):  LW600_APP53=lw600-r53 modal deploy experiments/lw600/run53_probe.py

  python3 experiments/lw600/run53_launch.py check
  python3 experiments/lw600/run53_launch.py spawn <qwen27|gemma27> smoke     -> call name <model>/smoke_r53 (function run53_smoke)
  python3 experiments/lw600/run53_launch.py arith <qwen27|gemma27> "<note>"  writes the cost arithmetic line for that model's production call
  python3 experiments/lw600/run53_launch.py spawn <qwen27|gemma27> run       -> call name <model>/run_r53 (function run53); refused unless the
                                                                              model's smoke is listed and an arith line for the model follows it
  python3 experiments/lw600/run53_launch.py status | fetch | spend [--for yesterday,today] | others | partial <model> <stage_tag>
Spawns are also refused until the foil file and the checked foil file exist and their sha256 lines are in run53_calls.txt.
Per model one smoke call and one production call (a second of either is refused; no spawn for a model once its production call is listed).
Limits (both models): smoke t_max 450 s, t_hard 500 s, Modal timeout 540 s; run t_max 2250 s, t_hard 2330 s, Modal timeout 2400 s; load watchdog
150 s; startup timeout 90 s. Worst case ((timeout + startup) at $0.095 per container-minute): smoke 630 s = $0.998, run 2490 s = $3.943, per
model $4.940 (cap $5.00), whole run $9.880 (cap $10.00). fetch writes results/lw600/run53_parts/<model>_<stage>_r53.json.
"""
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

APP = os.environ.get("LW600_APP53", "lw600-r53")
PREFIX = "lw600-r53"
FNS = {"smoke": "run53_smoke", "run": "run53"}
MODELS = ("qwen27", "gemma27")
VOL = "paperA-results"
HERE = Path(__file__).resolve().parent
WS = HERE.parents[1]
CALLS = HERE / "run53_calls.txt"
RES = WS / "results" / "lw600" / "run53_parts"
LIMITS = {"run": (2250.0, 2330.0), "smoke": (450.0, 500.0)}  # t_max, t_hard
MODAL_TIMEOUT_S = {"run": 2400, "smoke": 540}
STARTUP_TIMEOUT_S = 90
USD_PER_MIN = 0.095
CAP_MODEL = 5.0
CAP_RUN = 10.0


FOILS = HERE / "data" / "run53_foils_v1.json"
CHECKED = HERE / "data" / "run53_foils_checked_v1.json"


def _sha(p) -> str:
    import hashlib

    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def lines():
    return CALLS.read_text().splitlines() if CALLS.exists() else []


def logged():
    return [(p[1], p[2]) for p in (ln.split() for ln in lines()) if len(p) >= 3 and p[0] == "spawned"]


def worst_usd(stage=None) -> float:
    st = [stage] if stage else list(MODAL_TIMEOUT_S)
    return sum((MODAL_TIMEOUT_S[s] + STARTUP_TIMEOUT_S) / 60 * USD_PER_MIN for s in st)


def arith_text(model: str) -> str:
    s, r = worst_usd("smoke"), worst_usd("run")
    return (f"arith {model} rate ${USD_PER_MIN} per container-minute (H100); worst case per call = (Modal timeout + {STARTUP_TIMEOUT_S} s startup timeout): "
            f"smoke run53_smoke timeout {MODAL_TIMEOUT_S['smoke']} s -> {MODAL_TIMEOUT_S['smoke'] + STARTUP_TIMEOUT_S} s = "
            f"{(MODAL_TIMEOUT_S['smoke'] + STARTUP_TIMEOUT_S) / 60:.3f} min x {USD_PER_MIN} = ${s:.3f}; production run53 timeout {MODAL_TIMEOUT_S['run']} s -> "
            f"{MODAL_TIMEOUT_S['run'] + STARTUP_TIMEOUT_S} s = {(MODAL_TIMEOUT_S['run'] + STARTUP_TIMEOUT_S) / 60:.3f} min x {USD_PER_MIN} = ${r:.3f}; "
            f"{model} ${s + r:.3f} <= cap ${CAP_MODEL:.2f}; both models ${2 * (s + r):.3f} <= cap ${CAP_RUN:.2f}.")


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


def build_cfg(stage: str) -> dict:
    t_max, t_hard = LIMITS[stage]
    return {"tag": "_r53", "t_max": t_max, "t_hard": t_hard, "load_kill": 150}


def refuse(model: str, stage: str):
    if model not in MODELS:
        return f"model must be one of {MODELS}"
    if stage not in LIMITS:
        return f"stage must be one of {sorted(LIMITS)}"
    if worst_usd() > CAP_MODEL or 2 * worst_usd() > CAP_RUN:
        return "worst case above the cap"
    for f_ in (FOILS, CHECKED):
        if not f_.exists():
            return f"{f_.name} does not exist yet: no model call"
        if not any(ln.startswith("foils ") and f_.name in ln and _sha(f_) in ln for ln in lines()):
            return f"the sha256 of {f_.name} ({_sha(f_)}) is not recorded in {CALLS.name}"
    mine = [n for _, n in logged() if n.startswith(model + "/")]
    if any(n.split("/", 1)[1].startswith("run") for n in mine):
        return f"a production call of {model} is already listed in {CALLS.name}: no further spawn for {model}"
    if any(n.split("/", 1)[1].startswith(stage) for n in mine):
        return f"{model} already has a {stage} call in {CALLS.name} (at most one)"
    if (RES / f"{model}_{stage}_r53.json").exists():
        return f"{model}/{stage}_r53 already has a saved result"
    if stage == "run":
        L = lines()
        ism = [k for k, ln in enumerate(L) if ln.startswith("spawned ") and f" {model}/smoke_r53 " in ln]
        isa = [k for k, ln in enumerate(L) if ln.startswith(f"arith {model} ")]
        if not ism:
            return f"no smoke call of {model} listed: smoke first"
        if not isa or isa[-1] < ism[-1]:
            return f"write the cost arithmetic for {model} first (arith {model} after its smoke line)"
    return None


def _spawn(model: str, stage: str):
    import modal

    why = refuse(model, stage)
    if why:
        raise SystemExit(why)
    cfg = build_cfg(stage)
    name = f"{model}/{stage}{cfg['tag']}"
    fn = FNS[stage]
    call = modal.Function.from_name(APP, fn).spawn(model, stage, json.dumps(cfg))
    with open(CALLS, "a") as f:
        f.write(f"spawned {call.object_id} {name} app={APP} fn={fn} timeout={MODAL_TIMEOUT_S[stage]} cfg={json.dumps(cfg, separators=(',', ':'))} "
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
        print(f"calls file {CALLS.name}: {logged() or 'no Run 53 call yet'}")
        print(f"saved results in {RES.name}: {sorted(p.name for p in RES.glob('*.json')) if RES.exists() else 'none'}")
        for m in MODELS:
            for st in ("smoke", "run"):
                print(f"{m}/{st}_r53: {refuse(m, st) or 'may be spawned'}; cfg {build_cfg(st)}; timeout {MODAL_TIMEOUT_S[st]} s, worst ${worst_usd(st):.3f}")
        print(f"worst per model ${worst_usd():.3f} (cap {CAP_MODEL}); run ${2 * worst_usd():.3f} (cap {CAP_RUN})")
    elif c == "foils":  # records the sha256 of the data files fixed before any model call (and of the reused Run 52b loop)
        extra = [HERE / "data" / "run52b_forms_v2.json", HERE / "run52b_probe.py", HERE / "run53_probe.py"]
        with open(CALLS, "a") as f:
            for f_ in (FOILS, CHECKED, *extra):
                if not f_.exists():
                    raise SystemExit(f"{f_.name} missing")
                f.write(f"foils {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} experiments/lw600/{f_.relative_to(HERE)} sha256 {_sha(f_)}"
                        f"{' ' + ' '.join(argv[1:]) if argv[1:] and f_ == FOILS else ''}\n")
        for ln in lines()[-(2 + len(extra)):]:
            print(ln)
    elif c == "arith":
        model = argv[1]
        if model not in MODELS:
            raise SystemExit("model?")
        note = " ".join(argv[2:])
        with open(CALLS, "a") as f:
            f.write(arith_text(model) + (f" {note}" if note else "") + f" {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}\n")
        print(lines()[-1])
    elif c == "spawn":
        _spawn(argv[1], argv[2])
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
        print(f"Run 53 ({PREFIX}) {periods} ${tot:.2f}; by period {per}; hourly {hourly}")
        dest = RES.parent / "run53_spend.json"
        hist = json.loads(dest.read_text())["checks"] if dest.exists() else []
        hist.append({"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "periods": periods, "run53_usd": tot, "by_period": per, "hourly": hourly})
        dest.write_text(json.dumps({"source": f"modal billing report --for <period> --resolution h --json, the app {PREFIX}", "checks": hist}, indent=1))
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
