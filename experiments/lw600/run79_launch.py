"""Launch and fetch Run 79 (experiments/lw600/run79_zero_incontext.py) on Modal.

From the workspace root, with MODAL_CONFIG_PATH=$PWD/modal.toml:
  modal deploy experiments/lw600/run79_zero_incontext.py
  python3 experiments/lw600/run79_launch.py spawn [--again]   one call, both question sets. A second call needs --again and room under the cap
  python3 experiments/lw600/run79_launch.py status            state of the calls, no scores
  python3 experiments/lw600/run79_launch.py fetch             saves the result to results/lw600/run79_parts/, prints no scores
  python3 experiments/lw600/run79_launch.py volume            if the return value is lost: the two files the container saved on the volume
  python3 experiments/lw600/run79_launch.py spend             billed so far (Modal's report)
Scores are read with run79_analyze.py only, because it checks the setup first. The container's log prints them, so do not open it before that.
"""
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

APP, FN, MODEL, VOL = "lw600-r79", "run79", "qwen27", "paperA-results"
HERE = Path(__file__).resolve().parent
RES = HERE.parents[1] / "results" / "lw600"
CALLS = HERE / "run79_calls.txt"
TIMEOUT_S, STARTUP_S, USD_PER_MIN, CAP_USD = 720, 90, 0.095, 2.00
WORST = (TIMEOUT_S + STARTUP_S) / 60 * USD_PER_MIN


def calls():
    return [ln.split()[1:3] for ln in CALLS.read_text().splitlines() if ln.startswith("spawned ")] if CALLS.exists() else []


def cfg(tag):
    return {"load_kill": 180, "stories": {"tag": tag, "t_max": 380.0, "t_hard": 430.0},
            "sums": {"tag": tag, "tasks": ["arith"], "t_max": 130.0, "t_hard": 140.0}}


def billed() -> float:
    """what Modal's report has for this app since 2026-12-24 (UTC); it can lag by some minutes"""
    from datetime import datetime, timezone

    from modal.billing import workspace_billing_report

    rows = workspace_billing_report(start=datetime(2026, 12, 24, tzinfo=timezone.utc))
    return sum(float(x["cost"]) for x in rows if str(x.get("description", "")).startswith(APP))


def state(fid):
    import modal

    try:
        return "done", modal.FunctionCall.from_id(fid).get(timeout=0)
    except TimeoutError:
        return "running", None
    except Exception as e:  # noqa: BLE001
        return f"ERROR {type(e).__name__}: {str(e)[:600]}", None


def brief(res):
    return (f"wall {res['wall_s'] / 60:.1f} min, edit check {'ok' if res['edit_check']['ok'] else 'NOT ok'}, errors {list(res['errors'])}, "
            + ", ".join(f"{s}: arm errors {list(res[s].get('errors', {}))}, skipped {res[s]['skipped']}" for s in ("stories", "sums") if s in res))


def main(argv):
    c = argv[0] if argv else ""
    if c == "spawn":
        import modal

        n = len(calls())
        if n and "--again" not in argv:
            raise SystemExit(f"already spawned, see {CALLS.name}")
        spent = billed() if n else 0.0
        if n >= 2 or spent + WORST > CAP_USD:
            raise SystemExit(f"not spawned: {n} calls, ${spent:.2f} billed, worst case of one more ${WORST:.2f}, cap ${CAP_USD:.2f}. Ask the user first")
        tag = "_b" if n else ""
        call = modal.Function.from_name(APP, FN).spawn("run", json.dumps(cfg(tag)))
        with open(CALLS, "a") as f:
            f.write(f"spawned {call.object_id} {MODEL}_run{tag} app={APP} worst_usd={WORST:.2f} cfg={json.dumps(cfg(tag), separators=(',', ':'))} "
                    f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}\n")
        print(CALLS.read_text().splitlines()[-1])
    elif c in ("status", "fetch"):
        for fid, name in calls():
            st, res = state(fid)
            print(f"{fid} {name}: {st}" + (f"; {brief(res)}" if res else ""))
            dest = RES / "run79_parts" / f"{name}.json"
            if c == "fetch" and res and not dest.exists():
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_text(json.dumps(res))
                print(f"saved {dest.relative_to(HERE.parents[1])}")
    elif c == "volume":
        for fid, name in calls():
            for s in ("stories", "sums"):
                dest = RES / "run79_parts" / f"{name}_{s}_volume.json"
                dest.parent.mkdir(parents=True, exist_ok=True)
                with tempfile.TemporaryDirectory() as td:
                    r = subprocess.run(["modal", "volume", "get", "--force", VOL, f"lw600/run79/{s}/{MODEL}/{name[len(MODEL) + 1:]}/results.json", f"{td}/r.json"],
                                       capture_output=True, text=True)
                    if r.returncode:
                        print(f"{name} {s}: not on the volume")
                        continue
                    dest.write_text(Path(td, "r.json").read_text())
                print(f"saved {dest.relative_to(HERE.parents[1])}, done {json.loads(dest.read_text()).get('done')}")
    elif c == "spend":
        usd = billed()
        dest = RES / "run79_spend.json"
        hist = json.loads(dest.read_text())["checks"] if dest.exists() else []
        hist.append({"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "run79_usd": round(usd, 4)})
        d = json.loads(dest.read_text()) if dest.exists() else {"source": f"modal.billing.workspace_billing_report from 2026-12-24 UTC, apps starting with {APP}"}
        dest.write_text(json.dumps(dict(d, checks=hist), indent=1))
        print(f"Run 79 billed so far: ${usd:.3f} (cap ${CAP_USD:.2f})")
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
