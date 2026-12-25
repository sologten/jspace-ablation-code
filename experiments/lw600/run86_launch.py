"""Launch and fetch Run 86 (experiments/lw600/run86_word_problems.py) on Modal.

From the workspace root, with MODAL_CONFIG_PATH=$PWD/modal.toml:
  modal deploy experiments/lw600/run86_word_problems.py
  python3 experiments/lw600/run86_launch.py spawn [job ...] [--again]   one call per job (default all three: qwen gemmaA gemmaB). A second call of a job
                                                                        needs --again and room under the cap
  python3 experiments/lw600/run86_launch.py status    state of the calls, no scores
  python3 experiments/lw600/run86_launch.py fetch     saves the results to results/lw600/run86_parts/, prints no scores
  python3 experiments/lw600/run86_launch.py spend     billed so far (Modal's report)
Scores are read with run86_analyze.py only, because it prints the checks first.
"""
import json
import sys
import time
from pathlib import Path

APP, FN = "lw600-r86", "run86"
ALL = ("qwen", "gemmaA", "gemmaB")
HERE = Path(__file__).resolve().parent
RES = HERE.parents[1] / "results" / "lw600"
CALLS = HERE / "run86_calls.txt"
TIMEOUT_S, STARTUP_S, USD_PER_MIN, CAP_USD = 720, 90, 0.095, 4.00
WORST = (TIMEOUT_S + STARTUP_S) / 60 * USD_PER_MIN


def calls():
    return [ln.split()[1:3] for ln in CALLS.read_text().splitlines() if ln.startswith("spawned ")] if CALLS.exists() else []


def billed() -> float:
    """what Modal's report has for this app since 2026-12-25 (UTC); it can lag by some minutes"""
    from datetime import datetime, timezone

    from modal.billing import workspace_billing_report

    rows = workspace_billing_report(start=datetime(2026, 12, 25, tzinfo=timezone.utc))
    return sum(float(x["cost"]) for x in rows if str(x.get("description", "")) == APP)


def state(fid):
    import modal

    try:
        return "done", modal.FunctionCall.from_id(fid).get(timeout=0)
    except TimeoutError:
        return "running", None
    except Exception as e:  # noqa: BLE001
        return f"ERROR {type(e).__name__}: {str(e)[:600]}", None


def brief(r):
    return f"wall {r['wall_s'] / 60:.1f} min, edit check {'ok' if r['edit_check']['ok'] else 'NOT ok'}, sets {list(r['sets'])}, errors {list(r['errors'])}, skipped {r['skipped']}"


def main(argv):
    c = argv[0] if argv else ""
    if c == "spawn":
        import modal

        jobs = [a for a in argv[1:] if a in ALL] or list(ALL)
        before = [n for _, n in calls()]
        for job in jobs:
            n = sum(x.split("_")[0] == job for x in before)
            if n and "--again" not in argv:
                raise SystemExit(f"{job} already spawned, see {CALLS.name}")
            # room under the cap: every earlier call at its real time if it is done, else at its worst case
            used = sum((state(f)[1] or {}).get("wall_s", TIMEOUT_S + STARTUP_S) / 60 * USD_PER_MIN + 0.05 for f, _ in calls()) if before else len([x for x in calls()]) * WORST
            if used + WORST > CAP_USD:
                raise SystemExit(f"{job} not spawned: about ${used:.2f} used, worst case of one more ${WORST:.2f}, cap ${CAP_USD:.2f}. Ask the owner first")
            tag = f"_{n + 1}" if n else ""
            cfg = {"tag": tag, "t_max": 600, "load_kill": 240}
            call = modal.Function.from_name(APP, FN).spawn(job, "run", json.dumps(cfg))
            with open(CALLS, "a") as f:
                f.write(f"spawned {call.object_id} {job}_run{tag} app={APP} worst_usd={WORST:.2f} cfg={json.dumps(cfg, separators=(',', ':'))} {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}\n")
            print(CALLS.read_text().splitlines()[-1])
    elif c in ("status", "fetch"):
        for fid, name in calls():
            st, res = state(fid)
            print(f"{fid} {name}: {st}" + (f"; {brief(res)}" if res else ""))
            dest = RES / "run86_parts" / f"{name}.json"
            if c == "fetch" and res and not dest.exists():
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_text(json.dumps(res))
                print(f"  saved {dest.relative_to(HERE.parents[1])}")
    elif c == "spend":
        usd = billed()
        dest = RES / "run86_spend.json"
        d = json.loads(dest.read_text()) if dest.exists() else {"source": f"modal.billing.workspace_billing_report from 2026-12-25 UTC, app {APP}", "checks": []}
        d["checks"].append({"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "run86_usd": round(usd, 4)})
        dest.write_text(json.dumps(d, indent=1))
        print(f"Run 86 billed so far: ${usd:.3f} (cap ${CAP_USD:.2f})")
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
