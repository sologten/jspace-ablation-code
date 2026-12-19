"""Launch, poll and fetch Run 58 (experiments/lw600/run58_probe.py) on Modal. Stdlib + modal only (runs in the VM's mvenv).

Every command needs:  . $HOME/mvenv/bin/activate && export MODAL_CONFIG_PATH=<workspace>/modal.toml && cd <workspace>
Deploy once (from the workspace root):  LW600_APP58=lw600-r58 modal deploy experiments/lw600/run58_probe.py
  python3 experiments/lw600/run58_launch.py check
  python3 experiments/lw600/run58_launch.py spawn names|avoid|swap smoke|run
  python3 experiments/lw600/run58_launch.py review names|avoid|swap "<what the smoke call showed>"
  python3 experiments/lw600/run58_launch.py status | fetch | spend | partial <test> <stage>
spawn starts the function on Modal's side (Function.from_name(...).spawn(), which survives a client disconnect). Calls are logged to
experiments/lw600/run58_calls.txt, results go to results/lw600/run58_parts/, spend is appended to results/lw600/run58_spend.json.

Rules, all checked before a spawn:
  - one production call per test, and at most two smoke calls per test;
  - a production call needs a finished smoke call of the same test and a review line written after it (the review command);
  - worst case of a call = (Modal timeout + 90 s startup timeout) x $0.095 per container-minute; a call is refused if the worst cases of
    every call so far plus its own are above the cap of $30.00 for the whole of Run 58;
  - a call is refused if its results directory already exists on the volume, or if the listing of the volume fails.
The cfg of each call is the base run's own (run44_launch.build_cfg, Run 12a's calls, run45_launch.build_cfg) with the tag "_r58jpp" and, for
names, the arms clean, the mean reset, its random control and the zero reset. A second smoke call of a test gets the tag "_r58jppb".
"""
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

APP = os.environ.get("LW600_APP58", "lw600-r58")
PREFIX = "lw600-r58"
VOL = "paperA-results"
MODEL = "qwen27"
TAG = "_r58jpp"
HERE = Path(__file__).resolve().parent
WS = HERE.parents[1]
CALLS = HERE / "run58_calls.txt"
RES = WS / "results" / "lw600" / "run58_parts"
SPEND = WS / "results" / "lw600" / "run58_spend.json"
TESTS = {
    "names": {"fn": {"smoke": "names_smoke", "run": "names"}, "dir": "run44"},
    "avoid": {"fn": {"smoke": "avoid_smoke", "run": "avoid"}, "dir": "run12a"},
    "swap": {"fn": {"smoke": "swap_smoke", "run": "swap"}, "dir": "run45"},
}
TIMEOUT = {"names": {"smoke": 360, "run": 1230}, "avoid": {"smoke": 1200, "run": 2400}, "swap": {"smoke": 420, "run": 1260}}  # as in run58_probe.py
AVOID_T_MAX = {"smoke": 900.0, "run": 1800.0}  # Run 12a's calls (run12a_calls.txt)
NAMES_ARMS = ["clean", "jin|29-59|k10|chat", "rs|29-59|k10|chat", "jz|28-59|k10|zero"]
STARTUP_TIMEOUT_S = 90
USD_PER_MIN = 0.095
CAP_USD = 30.0
MAX_CALLS = {"smoke": 2, "run": 1}


def _load(fname: str):
    spec = importlib.util.spec_from_file_location(fname[:-3] + "_for58", HERE / fname)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def entries():
    """the calls file as (kind, id or test, name or text) rows: spawned lines and review lines"""
    out = []
    if CALLS.exists():
        for line in CALLS.read_text().splitlines():
            p = line.split()
            if len(p) >= 3 and p[0] == "spawned":
                out.append(("spawned", p[1], p[2]))
            elif len(p) >= 2 and p[0] == "reviewed":
                out.append(("reviewed", p[1], " ".join(p[2:])))
    return out


def logged():
    return [(fid, name) for kind, fid, name in entries() if kind == "spawned"]


def split_name(name: str):
    """'names/smoke' or 'names/smoke_b' -> (test, stage, letter)"""
    test, rest = name.split("/", 1)
    stage, _, letter = rest.partition("_")
    return test, stage, letter


def call_tag(letter: str) -> str:
    return TAG + letter


def worst_usd(test: str, stage: str) -> float:
    return (TIMEOUT[test][stage] + STARTUP_TIMEOUT_S) / 60 * USD_PER_MIN


def committed_usd() -> float:
    return sum(worst_usd(*split_name(n)[:2]) for _, n in logged())


def build_cfg(test: str, stage: str, tag: str) -> dict:
    if test == "names":
        cfg = _load("run44_launch.py").build_cfg(stage)
        cfg["tag"] = tag
        cfg["arms"] = list(NAMES_ARMS)
        return cfg
    if test == "avoid":
        return {"tag": tag, "t_max": AVOID_T_MAX[stage]}
    if test == "swap":
        return _load("run45_launch.py").build_cfg(stage, tag)
    raise SystemExit(f"unknown test {test}")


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


def vol_dirs(test: str):
    """names of the results directories of the base run on the volume, or None if the listing failed"""
    r = subprocess.run(["modal", "volume", "ls", VOL, f"lw600/{TESTS[test]['dir']}/{MODEL}"], capture_output=True, text=True)
    if r.returncode != 0:
        return None
    return [ln.strip().rstrip("/").split("/")[-1] for ln in r.stdout.splitlines() if ln.strip().startswith("lw600/")]


def next_name(test: str, stage: str):
    n = sum(1 for _, nm in logged() if split_name(nm)[:2] == (test, stage))
    letter = "" if n == 0 else "bcdefgh"[n - 1]
    return (f"{test}/{stage}" + (f"_{letter}" if letter else "")), letter, n


def refusal(test: str, stage: str):
    """why the next call of (test, stage) may not be spawned, or None"""
    if test not in TESTS or stage not in ("smoke", "run"):
        return "usage: spawn names|avoid|swap smoke|run"
    name, letter, n = next_name(test, stage)
    if n >= MAX_CALLS[stage]:
        return f"{test}/{stage} already has {n} call(s) (limit {MAX_CALLS[stage]})"
    if stage == "run":
        smokes = [(fid, nm) for fid, nm in logged() if split_name(nm)[:2] == (test, "smoke")]
        if not smokes:
            return f"no smoke call of {test} is recorded"
        if not any(kind == "reviewed" and fid == f"{test}/smoke" for kind, fid, _ in entries()):
            return f"no review line for {test}/smoke (use the review command after reading the smoke result)"
    w = committed_usd() + worst_usd(test, stage)
    if w > CAP_USD:
        return f"worst case of all calls would be ${w:.2f}, above the ${CAP_USD:.2f} cap"
    dirs = vol_dirs(test)
    if dirs is None:
        return "the volume could not be listed, so the results directory cannot be shown to be new"
    if f"{stage}{call_tag(letter)}" in dirs:
        return f"the results directory {stage}{call_tag(letter)} already exists under lw600/{TESTS[test]['dir']}/{MODEL}"
    return None


def _spawn(test: str, stage: str) -> None:
    import modal

    why = refusal(test, stage)
    if why:
        raise SystemExit(why)
    name, letter, _ = next_name(test, stage)
    cfg = build_cfg(test, stage, call_tag(letter))
    fn = TESTS[test]["fn"][stage]
    call = modal.Function.from_name(APP, fn).spawn(MODEL, stage, json.dumps(cfg))
    shown = {k: v for k, v in cfg.items() if k not in ("hard", "keep_items")}
    extra = f" (+ hard {len(cfg['hard'])}, keep_items {len(cfg['keep_items'])})" if "hard" in cfg else ""
    with open(CALLS, "a") as f:
        f.write(f"spawned {call.object_id} {name} app={APP} fn={fn} modal_timeout={TIMEOUT[test][stage]} worst_usd={worst_usd(test, stage):.4f} "
                f"cfg={json.dumps(shown, separators=(',', ':'))}{extra} {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}\n")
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
        print(f"worst case of the calls so far ${committed_usd():.3f}; cap ${CAP_USD:.2f}")
        for t in TESTS:
            for st in ("smoke", "run"):
                print(f"{t}/{st}: {refusal(t, st) or 'may be spawned'}; Modal timeout {TIMEOUT[t][st]} s; worst ${worst_usd(t, st):.3f}")
        print(f"worst case of one smoke and one production call of every test: ${sum(worst_usd(t, s) for t in TESTS for s in ('smoke', 'run')):.3f}")
    elif c == "spawn":
        _spawn(argv[1], argv[2])
    elif c == "review":
        test = argv[1]
        if test not in TESTS or len(argv) < 3 or not argv[2].strip():
            raise SystemExit("usage: review names|avoid|swap \"<what the smoke call showed>\"")
        if not any(split_name(nm)[:2] == (test, "smoke") for _, nm in logged()):
            raise SystemExit(f"no smoke call of {test} is recorded")
        with open(CALLS, "a") as f:
            f.write(f"reviewed {test}/smoke {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} {' '.join(argv[2:]).strip()}\n")
        print(CALLS.read_text().splitlines()[-1], flush=True)
    elif c == "status":
        for fid, name in logged():
            st, res = _state(fid)
            extra = ""
            if isinstance(res, dict):
                extra = (f" wall {res.get('wall_s', 0) / 60:.1f} min, lens_rev {res.get('lens_rev')}, skipped {res.get('skipped')}, "
                         f"errors {list((res.get('errors') or {}))}")
            print(f"{fid} {name:14s} {st}{extra}", flush=True)
    elif c == "fetch":
        RES.mkdir(parents=True, exist_ok=True)
        for fid, name in logged():
            test, stage, letter = split_name(name)
            dest = RES / f"{test}_{MODEL}_{stage}{('_' + letter) if letter else ''}.json"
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
        test, stage = argv[1], argv[2]
        letter = argv[3] if len(argv) > 3 else ""
        RES.mkdir(parents=True, exist_ok=True)
        remote = f"lw600/{TESTS[test]['dir']}/{MODEL}/{stage}{call_tag(letter)}/results.json"
        with tempfile.TemporaryDirectory() as td:
            dst = Path(td) / "f.json"
            r = subprocess.run(["modal", "volume", "get", "--force", VOL, remote, str(dst)], capture_output=True, text=True)
            if r.returncode != 0 or not dst.exists():
                print(f"{test}/{stage}: no results file yet ({(r.stderr or r.stdout)[-300:]})")
                return
            d = json.loads(dst.read_text())
        out = RES / f"{test}_{MODEL}_{stage}{('_' + letter) if letter else ''}_partial.json"
        out.write_text(json.dumps(d))
        print(f"wrote {out.name}: wall {d.get('wall_s', 0) / 60:.1f} min, lens_rev {d.get('lens_rev')}, done {d.get('done')}")
        for line in d.get("log", [])[-12:]:
            print("  " + line[:300])
    elif c == "spend":
        rows = _bill("today") + _bill("yesterday")
        mine = [x for x in rows if str(x.get("description", "")) == PREFIX]
        tot = sum(float(x["cost"]) for x in mine)
        lw = sum(float(x["cost"]) for x in rows if str(x.get("description", "")).startswith("lw600"))
        print(f"Run 58 ({PREFIX}) billed ${tot:.4f} (today + yesterday UTC); every lw600 app ${lw:.4f}; worst case of the calls so far ${committed_usd():.3f}; "
              f"cap ${CAP_USD:.2f}")
        SPEND.parent.mkdir(parents=True, exist_ok=True)
        hist = json.loads(SPEND.read_text())["checks"] if SPEND.exists() else []
        hist.append({"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "run58_usd": tot, "lw600_usd": lw, "calls": [n for _, n in logged()]})
        SPEND.write_text(json.dumps({"source": f"modal billing report --for today/yesterday --json, the app {PREFIX}", "checks": hist}, indent=1))
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
