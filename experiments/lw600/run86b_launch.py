"""Launch and fetch Run 86's addendum 1 (experiments/lw600/run86b_digit_sums.py) on Modal: spawn | status | fetch, as run86_launch.py.
One call. Its worst case and the three calls of Run 86 at their real times stay under the cap of $4.00.
"""
import json
import sys
import time

import modal
import run86_launch as L

APP, FN, JOB = "lw600-r86b", "run86b", "qwenB"
CALLS = L.HERE / "run86b_calls.txt"
WORST = (480 + 90) / 60 * L.USD_PER_MIN


def main(c):
    ids = [ln.split()[1:3] for ln in CALLS.read_text().splitlines()] if CALLS.exists() else []
    if c == "spawn":
        used = sum(json.loads((L.RES / "run86_parts" / f"{j}_run.json").read_text())["wall_s"] / 60 * L.USD_PER_MIN + 0.05 for j in L.ALL)
        if ids or used + WORST > L.CAP_USD:
            raise SystemExit(f"not spawned: calls {ids}, about ${used:.2f} used, worst case ${WORST:.2f}, cap ${L.CAP_USD:.2f}")
        call = modal.Function.from_name(APP, FN).spawn(JOB, "run", json.dumps({"tag": "", "t_max": 420, "load_kill": 240}))
        CALLS.write_text(f"spawned {call.object_id} {JOB}_run app={APP} used_usd={used:.2f} worst_usd={WORST:.2f} {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}\n")
        print(CALLS.read_text())
    else:
        for fid, name in ids:
            st, res = L.state(fid)
            print(f"{fid} {name}: {st}" + (f"; {L.brief(res)}" if res else ""))
            dest = L.RES / "run86_parts" / f"{name}.json"
            if c == "fetch" and res and not dest.exists():
                dest.write_text(json.dumps(res))
                print(f"  saved {dest.name}")


main(sys.argv[1] if len(sys.argv) > 1 else "status")
