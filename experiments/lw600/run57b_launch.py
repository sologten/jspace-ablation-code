"""Launch, poll and fetch Run 57b (experiments/lw600/run57b_probe.py; LW600_prereg_run57b.md) on Modal. Stdlib + modal only (runs in the VM's mvenv).
Run 57's launcher with Run 57b's app (lw600-r57b), functions (run57b_smoke, run57b), calls file, results folder; both calls run all 192 rows.

Every command needs:  . $HOME/mvenv/bin/activate && export MODAL_CONFIG_PATH=<workspace>/modal.toml && cd <workspace>
Deploy once, after run57_make_data.py has written the data files:  LW600_APP57B=lw600-r57b modal deploy experiments/lw600/run57b_probe.py

  python3 experiments/lw600/run57b_launch.py check
  python3 experiments/lw600/run57b_launch.py foils "<note>"                    sha256 of the item file, the derived data files and the code
  python3 experiments/lw600/run57b_launch.py arith <model> <smoke|run> "<note>" the worst-case cost line for that call (before its spawn)
  python3 experiments/lw600/run57b_launch.py ok <model> "<note>"                records that the model's previous call passed its checks
  python3 experiments/lw600/run57b_launch.py spawn <model> <smoke|run>
  python3 experiments/lw600/run57b_launch.py status | fetch | spend [--for yesterday,today] | others | partial <model> <stage_tag>
Rules enforced by spawn: the foils lines exist and every recorded sha256 equals the file's now; an arith line for the model and stage after the
last foils line; at most one smoke and one production call per model; production only with an ok line for the model after its smoke call.
Every call gets cfg r57_rows = all rows of run57_rows_v1.json (rows_all), whose sha256 is recorded in the foils lines.
Limits: smoke t_max 760 s, t_hard 820 s, Modal timeout 900 s; production t_max 3300 s, t_hard 3450 s, timeout 3600 s; load watchdog 150 s;
startup timeout 90 s. Worst case per call (timeout + 90 s) x $0.095 per container-minute: smoke $1.5675, production $5.8425; four calls $14.82
(the plan: $1.57, $5.84, $14.82 in all; cap for Run 57b $15.00).
fetch writes results/lw600/run57b_parts/<model>_<stage>_r57b.json.
"""
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

APP = os.environ.get("LW600_APP57B", "lw600-r57b")
PREFIX = "lw600-r57b"
FNS = {"smoke": "run57b_smoke", "run": "run57b"}
MODELS = ("qwen27", "gemma27")
VOL = "paperA-results"
HERE = Path(__file__).resolve().parent
WS = HERE.parents[1]
CALLS = HERE / "run57b_calls.txt"
CALLS57 = HERE / "run57_calls.txt"
RES = WS / "results" / "lw600" / "run57b_parts"
LIMITS = {"smoke": (760.0, 820.0), "run": (3300.0, 3450.0)}
MODAL_TIMEOUT_S = {"smoke": 900, "run": 3600}
STARTUP_TIMEOUT_S = 90
USD_PER_MIN = 0.095
CAP_RUN = 15.00
CAP_CALL = {"smoke": 1.57, "run": 5.84}  # the plan's per-call worst cases (rounded to the cent)
DATA = HERE / "data"
FIXED = [DATA / n for n in ("run57_pairs_v1.json", "run57_items_mh_v1.json", "run57_items_ps_v1.json", "run57_items22_v1.json", "run57_foils_v1.json",
                            "run57_forms_v1.json", "run57_foils_checked_v1.json", "run57_rows_v1.json")]
CODE = [HERE / n for n in ("run57b_probe.py", "run57b_analyze.py", "run57b_cputest.py", "run57b_launch.py", "run57_make_data.py", "run57_probe.py", "run57_analyze.py", "run57_cputest.py", "run53e_probe.py", "run53c_probe.py",
                           "run53b_probe.py", "run53_probe.py", "run52b_probe.py", "run52_probe.py")]


def _sha(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def lines():
    return CALLS.read_text().splitlines() if CALLS.exists() else []


def logged():
    return [(p[1], p[2]) for p in (ln.split() for ln in lines()) if len(p) >= 3 and p[0] == "spawned"]


def worst(stage: str) -> float:
    return (MODAL_TIMEOUT_S[stage] + STARTUP_TIMEOUT_S) / 60 * USD_PER_MIN


def arith_text(model: str, stage: str) -> str:
    w = worst(stage)
    allw = 2 * worst("smoke") + 2 * worst("run")
    return (f"arith {model} {stage} rate ${USD_PER_MIN} per container-minute (H100); worst case of this call = (Modal timeout {MODAL_TIMEOUT_S[stage]} s + "
            f"{STARTUP_TIMEOUT_S} s startup) = {(MODAL_TIMEOUT_S[stage] + STARTUP_TIMEOUT_S) / 60:.3f} min x {USD_PER_MIN} = ${w:.4f} (plan: ${CAP_CALL[stage]:.2f}"
            f"{', the plan rounds this to the cent' if w > CAP_CALL[stage] else ''}); all four calls at worst ${allw:.4f} <= cap ${CAP_RUN:.2f} for the run: "
            f"{'fits' if allw <= CAP_RUN else 'DOES NOT FIT'}.")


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


def plist_path(model):
    return WS / "results" / "lw600" / f"run57_production_list_{model}.json"


def build_cfg(model: str, stage: str) -> dict:
    t_max, t_hard = LIMITS[stage]
    cfg = {"tag": "_r57b", "t_max": t_max, "t_hard": t_hard, "load_kill": 150}
    cfg["r57_rows"] = json.loads((DATA / "run57_rows_v1.json").read_text())["rows_all"]
    return cfg


def refuse(model: str, stage: str):
    if model not in MODELS:
        return f"model must be one of {MODELS}"
    if stage not in LIMITS:
        return f"stage must be one of {sorted(LIMITS)}"
    if 2 * worst("smoke") + 2 * worst("run") > CAP_RUN:
        return "worst case above the cap for the run"
    L = lines()
    L57 = CALLS57.read_text() if CALLS57.exists() else ""
    for f_ in FIXED:
        if _sha(f_) not in L57:
            return f"{f_.name}: its sha256 is not the one recorded in {CALLS57.name} (the data files of Run 57 must be unchanged)"
    for f_ in FIXED + CODE:
        if not f_.exists():
            return f"{f_.name} does not exist: no model call"
        if not any(ln.startswith("foils ") and f" {f_.relative_to(WS)} " in ln + " " and _sha(f_) in ln for ln in L):
            return f"the current sha256 of {f_.name} ({_sha(f_)[:12]}...) is not recorded in a foils line of {CALLS.name}"
    mine = [n for _, n in logged() if n.startswith(model + "/")]
    if any(n.split("/", 1)[1].startswith(stage) for n in mine):
        return f"{model} already has a {stage} call in {CALLS.name} (at most one)"
    isa = [k for k, ln in enumerate(L) if ln.startswith(f"arith {model} {stage} ")]
    isf = [k for k, ln in enumerate(L) if ln.startswith("foils ")]
    if not isa or isa[-1] < isf[-1]:
        return f"write the cost arithmetic for {model} {stage} first (after the foils lines)"
    if stage == "run":
        sm = [k for k, ln in enumerate(L) if ln.startswith("spawned ") and f" {model}/smoke" in ln]
        ok = [k for k, ln in enumerate(L) if ln.startswith(f"ok {model} ")]
        if not sm or not ok or ok[-1] < sm[-1]:
            return f"no ok line for {model} after its smoke call"
    if (RES / f"{model}_{stage}_r57b.json").exists():
        return f"{model}/{stage}_r57b already has a saved result"
    return None


def _spawn(model: str, stage: str):
    import modal

    why = refuse(model, stage)
    if why:
        raise SystemExit(why)
    cfg = build_cfg(model, stage)
    name = f"{model}/{stage}{cfg['tag']}"
    fn = FNS[stage]
    call = modal.Function.from_name(APP, fn).spawn(model, stage, json.dumps(cfg))
    short = {k: (v if k != "r57_rows" else f"<{len(v)} rows, sha256 {hashlib.sha256(json.dumps(v).encode()).hexdigest()[:16]}>") for k, v in cfg.items()}
    with open(CALLS, "a") as f:
        f.write(f"spawned {call.object_id} {name} app={APP} fn={fn} timeout={MODAL_TIMEOUT_S[stage]} cfg={json.dumps(short, separators=(',', ':'))} "
                f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}\n")
    print(lines()[-1], flush=True)


def _json_tail(s: str):
    i = s.find("[")
    return json.loads(s[i:]) if i >= 0 else []


def _append(text: str):
    with open(CALLS, "a") as f:
        f.write(text + f" {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}\n")
    print(lines()[-1])


def main(argv) -> None:
    if not argv:
        raise SystemExit(__doc__)
    c = argv[0]
    if c == "check":
        print(f"calls file {CALLS.name}: {logged() or 'no Run 57b call yet'}")
        print(f"saved results in {RES.name}: {sorted(p.name for p in RES.glob('*.json')) if RES.exists() else 'none'}")
        for m in MODELS:
            for st in ("smoke", "run"):
                print(f"{m}/{st}_r57b: {refuse(m, st) or 'may be spawned'}; timeout {MODAL_TIMEOUT_S[st]} s, worst ${worst(st):.4f}")
        print(f"four calls at worst ${2 * worst('smoke') + 2 * worst('run'):.4f} (cap {CAP_RUN})")
    elif c == "foils":
        note = " ".join(argv[1:])
        ts = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        with open(CALLS, "a") as f:
            for f_ in FIXED + CODE:
                if not f_.exists():
                    raise SystemExit(f"{f_.name} missing")
                f.write(f"foils {ts} {f_.relative_to(WS)} sha256 {_sha(f_)}{' ' + note if note and f_ == FIXED[0] else ''}\n")
        for ln in lines()[-len(FIXED + CODE):]:
            print(ln)
    elif c == "arith":
        model, stage = argv[1], argv[2]
        if model not in MODELS or stage not in LIMITS:
            raise SystemExit("model / stage?")
        _append(arith_text(model, stage) + (f" {' '.join(argv[3:])}" if argv[3:] else ""))
    elif c == "ok":
        _append(f"ok {argv[1]} {' '.join(argv[2:])}")
    elif c == "spawn":
        _spawn(argv[1], argv[2])
    elif c == "status":
        for fid, name in logged():
            st, res = _state(fid)
            extra = f" wall {res.get('wall_s', 0) / 60:.1f} min, usd_est {res.get('usd_est', 0):.2f}" if isinstance(res, dict) else ""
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
        if dest.exists():
            raise SystemExit(f"{dest.name} exists: not overwritten")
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
        tot, per, hourly = 0.0, {}, []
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
        print(f"Run 57b ({PREFIX}) {periods} ${tot:.2f}; by period {per}; hourly {hourly}")
        k = 1
        dest = RES.parent / "run57b_spend.json"
        while dest.exists():  # a new file per check (no file is overwritten)
            k += 1
            dest = RES.parent / f"run57b_spend_{k}.json"
        dest.write_text(json.dumps({"source": f"modal billing report --for <period> --resolution h --json, the app {PREFIX}",
                                    "check": {"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "periods": periods, "run57_usd": tot,
                                              "by_period": per, "hourly": hourly}}, indent=1))
        print(f"wrote {dest.name}")
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
