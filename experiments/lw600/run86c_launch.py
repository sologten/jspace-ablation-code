"""Launch and fetch Run 86's addendum 2 (experiments/lw600/run86c_partial.py) on Modal: spawn | status | fetch, as run86_launch.py.
Two calls. Their worst case and the four calls before them at their real times stay under the cap of $4.00.
"""
import json
import sys
import time

import modal
import run86_launch as L

APP, FN = "lw600-r86c", "run86c"
JOBS = {"gemmaC": {"tag": "", "t_max": 380, "load_kill": 150, "hard_stop": 460}, "qwenC": {"tag": "", "t_max": 150, "load_kill": 110, "hard_stop": 180}}
CALLS = L.HERE / "run86c_calls.txt"
WORST = sum((c["hard_stop"] + 90) / 60 * L.USD_PER_MIN for c in JOBS.values())


def main(c):
    ids = [ln.split()[1:3] for ln in CALLS.read_text().splitlines()] if CALLS.exists() else []
    if c == "spawn":
        used = sum(json.loads((L.RES / "run86_parts" / f"{j}_run.json").read_text())["wall_s"] / 60 * L.USD_PER_MIN + 0.05 for j in L.ALL + ("qwenB",))
        print(f"about ${used:.2f} used, worst case of both calls ${WORST:.2f}, cap ${L.CAP_USD:.2f}")
        if ids or used + WORST > L.CAP_USD:
            raise SystemExit("not spawned")
        for job, cfg in JOBS.items():
            call = modal.Function.from_name(APP, FN).spawn(job, "run", json.dumps(cfg))
            with open(CALLS, "a") as f:
                f.write(f"spawned {call.object_id} {job}_run app={APP} {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}\n")
        print(CALLS.read_text())
    elif c in ("status", "fetch"):
        for fid, name in ids:
            st, res = L.state(fid)
            print(f"{fid} {name}: {st}" + (f"; {L.brief(res)}" if res else ""))
            dest = L.RES / "run86_parts" / f"{name}.json"
            if c == "fetch" and res and not dest.exists():
                dest.write_text(json.dumps(res))
                print(f"  saved {dest.name}")
    else:
        raise SystemExit(__doc__)


main(sys.argv[1] if len(sys.argv) > 1 else "status")
