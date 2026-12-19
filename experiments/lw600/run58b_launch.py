"""Launch, poll and fetch Run 58b (experiments/lw600/run58b_probe.py) on Modal. Stdlib + modal only (runs in the VM's mvenv).

Every command needs:  . $HOME/mvenv/bin/activate && export MODAL_CONFIG_PATH=<workspace>/modal.toml && cd <workspace>
Deploy once (from the workspace root):  LW600_APP58B=lw600-r58b modal deploy experiments/lw600/run58b_probe.py
  python3 experiments/lw600/run58b_launch.py check
  python3 experiments/lw600/run58b_launch.py spawn twostep smoke|run
  python3 experiments/lw600/run58b_launch.py review twostep "<what the smoke call showed>"
  python3 experiments/lw600/run58b_launch.py status | fetch | spend | partial twostep <stage> [letter]
spawn starts the function on Modal's side (Function.from_name(...).spawn(), which survives a client disconnect). Calls are logged to
experiments/lw600/run58b_calls.txt, results go to results/lw600/run58b_parts/, spend is appended to results/lw600/run58b_spend.json.

Rules, all checked before a spawn:
  - one production call, and at most two smoke calls;
  - a production call needs a smoke call and a review line written after it (the review command);
  - worst case of a call = (Modal timeout + 90 s startup timeout) x $0.095 per container-minute; THE CAP IS SHARED WITH RUN 58: a call is
    refused if the worst cases of every call in run58_calls.txt (at Run 58's timeouts) and in run58b_calls.txt, plus its own, are above $30.00;
  - a call is refused if its results directory already exists on the volume, or if the listing of the volume fails.
The cfg is Run 53c's (tag, t_max, t_hard, load_kill) with the tag "_r58jpp", the time limits fitted to the Modal timeouts, conds53 the four
conditions of run58b_probe.CONDS, and for the smoke call full_clean False. A second smoke call gets the tag "_r58jppb".
"""
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

APP = os.environ.get("LW600_APP58B", "lw600-r58b")
PREFIX = "lw600-r58b"
PREFIX58 = "lw600-r58"
VOL = "paperA-results"
MODEL = "qwen27"
TAG = "_r58jpp"
HERE = Path(__file__).resolve().parent
WS = HERE.parents[1]
CALLS = HERE / "run58b_calls.txt"
CALLS58 = HERE / "run58_calls.txt"
RES = WS / "results" / "lw600" / "run58b_parts"
SPEND = WS / "results" / "lw600" / "run58b_spend.json"
TESTS = {"twostep": {"fn": {"smoke": "twostep_smoke", "run": "twostep"}, "dir": "run34"}}
TIMEOUT = {"twostep": {"smoke": 420, "run": 900}}  # as in run58b_probe.py
TIMEOUT58 = {"names": {"smoke": 360, "run": 1230}, "avoid": {"smoke": 1200, "run": 2400}, "swap": {"smoke": 420, "run": 1260}}  # as in run58_probe.py
CONDS = ["clean", "HEAVY|L0mean", "HEAVY|rand_raw", "HEAVY|L0zero"]  # as in run58b_probe.py
LIMITS = {"smoke": (300.0, 350.0), "run": (720.0, 800.0)}  # t_max, t_hard
LOAD_KILL = 150
STARTUP_TIMEOUT_S = 90
USD_PER_MIN = 0.095
CAP_USD = 30.0  # for Run 58 and Run 58b together
MAX_CALLS = {"smoke": 2, "run": 1}


def entries(path=None):
    """a calls file as (kind, id or test, name or text) rows: spawned lines and review lines"""
    path = CALLS if path is None else path
    out = []
    if path.exists():
        for line in path.read_text().splitlines():
            p = line.split()
            if len(p) >= 3 and p[0] == "spawned":
                out.append(("spawned", p[1], p[2]))
            elif len(p) >= 2 and p[0] == "reviewed":
                out.append(("reviewed", p[1], " ".join(p[2:])))
    return out


def logged(path=None):
    return [(fid, name) for kind, fid, name in entries(path) if kind == "spawned"]


def split_name(name: str):
    """'twostep/smoke' or 'twostep/smoke_b' -> (test, stage, letter)"""
    test, rest = name.split("/", 1)
    stage, _, letter = rest.partition("_")
    return test, stage, letter


def call_tag(letter: str) -> str:
    return TAG + letter


def worst_usd(test: str, stage: str, table=None) -> float:
    return ((table or TIMEOUT)[test][stage] + STARTUP_TIMEOUT_S) / 60 * USD_PER_MIN


def committed58_usd() -> float:
    """worst case of every spawned line of Run 58, at Run 58's timeouts"""
    return sum(worst_usd(*split_name(n)[:2], table=TIMEOUT58) for _, n in logged(CALLS58))


def committed58b_usd() -> float:
    return sum(worst_usd(*split_name(n)[:2]) for _, n in logged(CALLS))


def committed_usd() -> float:
    return committed58_usd() + committed58b_usd()


def build_cfg(test: str, stage: str, tag: str) -> dict:
    if test != "twostep":
        raise SystemExit(f"unknown test {test}")
    t_max, t_hard = LIMITS[stage]
    cfg = {"tag": tag, "t_max": t_max, "t_hard": t_hard, "load_kill": LOAD_KILL, "conds53": list(CONDS)}
    if stage == "smoke":
        cfg["full_clean"] = False
    return cfg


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
    """names of the results directories of the base harness on the volume, or None if the listing failed"""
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
        return "usage: spawn twostep smoke|run"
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
        return f"worst case of all Run 58 and Run 58b calls would be ${w:.2f}, above the shared ${CAP_USD:.2f} cap"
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
    with open(CALLS, "a") as f:
        f.write(f"spawned {call.object_id} {name} app={APP} fn={fn} modal_timeout={TIMEOUT[test][stage]} worst_usd={worst_usd(test, stage):.4f} "
                f"cfg={json.dumps(cfg, separators=(',', ':'))} {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}\n")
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
        print(f"worst case of the calls so far: Run 58 ${committed58_usd():.3f} + Run 58b ${committed58b_usd():.3f} = ${committed_usd():.3f}; "
              f"shared cap ${CAP_USD:.2f}")
        for t in TESTS:
            for st in ("smoke", "run"):
                print(f"{t}/{st}: {refusal(t, st) or 'may be spawned'}; Modal timeout {TIMEOUT[t][st]} s; worst ${worst_usd(t, st):.3f}")
        print(f"worst case of one smoke and one production call: ${sum(worst_usd(t, s) for t in TESTS for s in ('smoke', 'run')):.3f}")
    elif c == "spawn":
        _spawn(argv[1], argv[2])
    elif c == "review":
        test = argv[1] if len(argv) > 1 else ""
        if test not in TESTS or len(argv) < 3 or not argv[2].strip():
            raise SystemExit("usage: review twostep \"<what the smoke call showed>\"")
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
            print(f"{fid} {name:16s} {st}{extra}", flush=True)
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
        if len(argv) < 3 or argv[1] not in TESTS or argv[2] not in ("smoke", "run"):
            raise SystemExit("usage: partial twostep smoke|run [letter]")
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
        tot58 = sum(float(x["cost"]) for x in rows if str(x.get("description", "")) == PREFIX58)
        tot58b = sum(float(x["cost"]) for x in rows if str(x.get("description", "")) == PREFIX)
        lw = sum(float(x["cost"]) for x in rows if str(x.get("description", "")).startswith("lw600"))
        print(f"billed (today + yesterday UTC): Run 58 ({PREFIX58}) ${tot58:.4f}, Run 58b ({PREFIX}) ${tot58b:.4f}, together ${tot58 + tot58b:.4f}; "
              f"every lw600 app ${lw:.4f}; worst case of the calls so far ${committed_usd():.3f}; shared cap ${CAP_USD:.2f}")
        SPEND.parent.mkdir(parents=True, exist_ok=True)
        hist = json.loads(SPEND.read_text())["checks"] if SPEND.exists() else []
        hist.append({"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "run58_usd": tot58, "run58b_usd": tot58b, "lw600_usd": lw,
                     "calls58": [n for _, n in logged(CALLS58)], "calls58b": [n for _, n in logged()]})
        SPEND.write_text(json.dumps({"source": f"modal billing report --for today/yesterday --json, the apps {PREFIX58} and {PREFIX}", "checks": hist}, indent=1))
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
