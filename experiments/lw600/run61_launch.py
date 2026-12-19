"""Launch, poll and fetch Run 61 (experiments/lw600/run61_bd_swap.py) on Modal. Stdlib + modal only."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

APP = os.environ.get("LW600_APP61", "lw600-r61")
VOL = "paperA-results"
MODEL = "qwen27"
TAG = "_v1"
HERE = Path(__file__).resolve().parent
WS = HERE.parents[1]
CALLS = HERE / "run61_calls.txt"
RES = WS / "results" / "lw600" / "run61"

FN_NAME = {"smoke": "run61_smoke", "run": "run61"}
TIMEOUT = {"smoke": 420, "run": 960}
LIMITS = {"smoke": (300.0, 360.0), "run": (780.0, 870.0)}
LOAD_KILL = 180
STARTUP_TIMEOUT_S = 90
USD_PER_MIN = 0.095
CAP_USD = 10.0
MAX_CALLS = {"smoke": 2, "run": 1}


def entries(path: Path | None = None):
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


def logged(path: Path | None = None):
    return [(fid, name) for kind, fid, name in entries(path) if kind == "spawned"]


def split_name(name: str):
    stage, _, letter = name.partition("_")
    return stage, letter


def call_tag(letter: str) -> str:
    return TAG + letter


def worst_usd(stage: str) -> float:
    return (TIMEOUT[stage] + STARTUP_TIMEOUT_S) / 60.0 * USD_PER_MIN


def committed_usd() -> float:
    return sum(worst_usd(split_name(n)[0]) for _, n in logged())


def build_cfg(stage: str, tag: str) -> dict:
    t_max, t_hard = LIMITS[stage]
    return {"tag": tag, "t_max": t_max, "t_hard": t_hard, "load_kill": LOAD_KILL}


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


def vol_dirs():
    r = subprocess.run(["modal", "volume", "ls", VOL, f"lw600/run61/{MODEL}"], capture_output=True, text=True)
    if r.returncode != 0:
        if "No such file" in (r.stderr or "") or "not found" in (r.stderr or "").lower():
            return []
        return None
    return [ln.strip().rstrip("/").split("/")[-1] for ln in r.stdout.splitlines() if ln.strip().startswith("lw600/")]


def next_name(stage: str):
    n = sum(1 for _, nm in logged() if split_name(nm)[0] == stage)
    letter = "" if n == 0 else "bcdefgh"[n - 1]
    return (f"{stage}" + (f"_{letter}" if letter else "")), letter, n


def refusal(stage: str, *, check_vol: bool = True) -> str | None:
    if stage not in ("smoke", "run"):
        return "usage: spawn smoke|run"
    name, letter, n = next_name(stage)
    if n >= MAX_CALLS[stage]:
        return f"{stage} already has {n} call(s) (limit {MAX_CALLS[stage]})"
    if stage == "run":
        if not any(split_name(nm)[0] == "smoke" for _, nm in logged()):
            return "no smoke call is recorded yet"
        if not any(kind == "reviewed" and fid == "smoke" for kind, fid, _ in entries()):
            return "no review line for smoke"
    w = committed_usd() + worst_usd(stage)
    if w > CAP_USD:
        return f"worst case would be ${w:.2f}, above ${CAP_USD:.2f} cap"
    if check_vol:
        dirs = vol_dirs()
        if dirs is None:
            return "volume listing failed"
        if f"{stage}{call_tag(letter)}" in dirs:
            return f"results directory {stage}{call_tag(letter)} already exists"
    return None


def _spawn(stage: str) -> None:
    import modal

    why = refusal(stage, check_vol=True)
    if why:
        raise SystemExit(why)
    name, letter, _ = next_name(stage)
    cfg = build_cfg(stage, call_tag(letter))
    fn = FN_NAME[stage]
    call = modal.Function.from_name(APP, fn).spawn(MODEL, stage, json.dumps(cfg))
    with open(CALLS, "a") as f:
        f.write(
            f"spawned {call.object_id} {name} app={APP} fn={fn} modal_timeout={TIMEOUT[stage]} "
            f"worst_usd={worst_usd(stage):.4f} cfg={json.dumps(cfg, separators=(',', ':'))} "
            f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}\n"
        )
    print(CALLS.read_text().splitlines()[-1], flush=True)


def main(argv) -> None:
    if not argv:
        raise SystemExit(__doc__)
    c = argv[0]
    if c == "check":
        print(f"calls: {logged() or 'none'}")
        print(f"committed worst-case: ${committed_usd():.3f} / cap ${CAP_USD:.2f}")
        for st in ("smoke", "run"):
            print(f"  {st:5s}: {refusal(st, check_vol=True) or 'may be spawned'}; timeout={TIMEOUT[st]}s; worst=${worst_usd(st):.3f}")
    elif c == "spawn":
        _spawn(argv[1] if len(argv) > 1 else "")
    elif c == "review":
        if len(argv) < 2 or not argv[1].strip():
            raise SystemExit("usage: review \"<summary>\"")
        with open(CALLS, "a") as f:
            f.write(f"reviewed smoke {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} {' '.join(argv[1:]).strip()}\n")
        print(CALLS.read_text().splitlines()[-1], flush=True)
    elif c == "status":
        for fid, name in logged():
            st, res = _state(fid)
            extra = ""
            if isinstance(res, dict):
                extra = f" wall={res.get('wall_s', 0)/60:.1f}m skipped={res.get('skipped')} errors={list((res.get('errors') or {}))}"
            print(f"{fid} {name:10s} {st}{extra}", flush=True)
    elif c == "fetch":
        RES.mkdir(parents=True, exist_ok=True)
        for fid, name in logged():
            dest = RES / f"run61_{MODEL}_{name}.json"
            if dest.exists():
                print(f"{name}: already saved")
                continue
            st, res = _state(fid)
            if st == "done" and isinstance(res, dict):
                dest.write_text(json.dumps(res))
                print(f"{name}: saved {dest.name} (wall={res.get('wall_s', 0)/60:.1f}m)")
            else:
                print(f"{name}: {st}")
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
