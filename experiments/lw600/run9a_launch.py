"""Launch, poll and fetch Run 9a (experiments/lw600/run9a_lesion.py) on Modal. Stdlib + modal only (runs in the VM's mvenv).

Every command needs:  . $HOME/mvenv/bin/activate && export MODAL_CONFIG_PATH=<workspace>/modal.toml
Deploy once (from the workspace root):  LW600_APP9A=lw600-run9a modal deploy experiments/lw600/run9a_lesion.py

  python3 experiments/lw600/run9a_launch.py hard                      list the hard foils (Run 5 Jin10 real-word errors)
  python3 experiments/lw600/run9a_launch.py spawn <model> smoke|run [--tag _x] [--neutral]
  python3 experiments/lw600/run9a_launch.py status | fetch | spend
spawn reads k_d from Run 4 part Q and the hard foils from results/lw600/run5_summary.json: every Jin10 NAME failure on Run 5's
kept items whose type is a real word (related same-category, category or superordinate, part or associated, unrelated real
word), foil = its first word. Calls are logged to experiments/lw600/run9a_calls.txt; results go to results/lw600/run9a_parts/.
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

APP = os.environ.get("LW600_APP9A", "lw600-run9a")
PREFIX = "lw600-run9a"
HERE = Path(__file__).resolve().parent
WS = HERE.parents[1]
CALLS = HERE / "run9a_calls.txt"
RES = WS / "results" / "lw600" / "run9a_parts"
REAL = ("related same-category word", "category or superordinate word", "part or associated word", "unrelated real word")


def hard_list(model="qwen27"):
    items = json.loads((HERE / "data" / "anomia_items_v1.json").read_text())["items"]
    pos = {it["id"]: i for i, it in enumerate(items)}
    rows = json.loads((WS / "results" / "lw600" / "run5_summary.json").read_text())["models"][model]["errors_Jin10"]["all"]
    out = [[pos[r["id"]], r["word"]] for r in rows if r["type"] in REAL and r["word"]]
    return out, len(rows)


def logged():
    if not CALLS.exists():
        return []
    return [(p[1], p[2]) for p in (line.split() for line in CALLS.read_text().splitlines()) if len(p) >= 3 and p[0] == "spawned"]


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


def main(argv) -> None:
    if not argv:
        raise SystemExit(__doc__)
    c = argv[0]
    if c == "hard":
        h, n = hard_list()
        print(f"{len(h)} real-word Jin10 failures of {n}: {h}")
    elif c == "spawn":
        import modal

        tag = argv[argv.index("--tag") + 1] if "--tag" in argv else ""
        model, stage = [a for a in argv[1:] if not a.startswith("--") and a != tag][:2]
        kd = json.loads((WS / "results" / "lw600" / "run4_parts" / f"{model}_run_Q.json").read_text())["kd"]
        h, n = hard_list(model)
        cfg = {"tag": tag, "kd": int(kd), "hard": h, "neutral": "--neutral" in argv}
        call = modal.Function.from_name(APP, "run9a").spawn(model, stage, json.dumps(cfg))
        with open(CALLS, "a") as f:
            f.write(f"spawned {call.object_id} {model}/{stage}{tag} app={APP} kd={kd} hard={len(h)} neutral={cfg['neutral']} "
                    f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}\n")
        print(CALLS.read_text().splitlines()[-1])
    elif c == "status":
        for fid, name in logged():
            st, res = _state(fid)
            extra = f" wall {res.get('wall_s', 0)/60:.1f} min usd_est {res.get('usd_est', 0):.2f}" if isinstance(res, dict) else ""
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
                print(f"{fid} {name}: saved {dest.name} (wall {res.get('wall_s', 0)/60:.1f} min, usd_est {res.get('usd_est', 0):.2f})")
            else:
                print(f"{fid} {name}: {st}")
    elif c == "spend":
        r = subprocess.run(["modal", "billing", "report", "--for", "today", "--json"], capture_output=True, text=True)
        rows = json.loads(r.stdout)
        lw = [x for x in rows if str(x.get("description", "")).startswith("lw600")]
        r9 = [x for x in lw if str(x.get("description", "")).startswith(PREFIX)]
        tot9, totlw = sum(float(x["cost"]) for x in r9), sum(float(x["cost"]) for x in lw)
        print(f"Run 9a ({PREFIX}*) today ${tot9:.2f}; lw600 total today ${totlw:.2f}")
        dest = RES.parent / "run9a_spend.json"
        hist = json.loads(dest.read_text())["checks"] if dest.exists() else []
        hist.append({"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "run9a_usd": tot9, "lw600_today_usd": totlw})
        dest.write_text(json.dumps({"source": f"modal billing report --for today --json, apps starting with {PREFIX}", "checks": hist}, indent=1))
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
