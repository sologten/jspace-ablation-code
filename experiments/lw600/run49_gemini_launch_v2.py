"""Run 49: launcher for the v2 Gemini judging (run on the device, in the venv that has modal).

Preamble:  . $HOME/mvenv/bin/activate && export MODAL_CONFIG_PATH=$HOME/mnt/preference-workspace/modal.toml && cd $HOME/mnt/preference-workspace
  modal deploy experiments/lw600/run49_gemini_judge_v2.py            (app lw600-r49g2; secret gemini-dec2026-solog)
  python3 experiments/lw600/run49_gemini_launch_v2.py start [--pace 2.0] [--respawn]
        one spawn, three jobs in sequence: patients (1 h), strong (5 h), primary (5 h). Writes
        results/lw600/run49_judge/gemini_call_v2_<UTC>.json. Refuses if such a record exists, unless --respawn.
  python3 experiments/lw600/run49_gemini_launch_v2.py status
        counts per job from the state volume (valid, invalid, pending, transport counts). Read only.
  python3 experiments/lw600/run49_gemini_launch_v2.py fetch primary|strong|patients|all
        writes the judge's three output files (same names as the v1 launcher) only when every text has a final
        result; otherwise prints the counts and writes nothing. Refuses if the outputs exist.
"""
import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _load(name, fname):
    spec = importlib.util.spec_from_file_location(name, HERE / fname)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


L1 = _load("r49g_launch_v1", "run49_gemini_launch.py")   # input loading, output writing (unchanged)
J2 = _load("r49g_judge_v2", "run49_gemini_judge_v2.py")  # constants and helpers (modal is optional there)
JUDGE_DIR = L1.JUDGE_DIR
ORDER = J2.JOB_ORDER
STATE_VOLUME = J2.STATE_VOLUME


def build_jobs(judges, d=JUDGE_DIR):
    jobs = []
    for jd in judges:
        items, system_text, run_id = L1.inputs_for(jd, d)
        jobs.append({"name": jd, "kind": "patient" if jd == "patients" else "features", "run_id": run_id,
                     "items": items, "system_text": system_text,
                     "max_output_tokens": J2.MAX_TOKENS["strong" if jd in ("strong", "patients") else "primary"],
                     "wall_s": J2.WALL_S[jd]})
    return jobs


def read_state(run_id, prefix=J2.STATE_PREFIX):
    """State dict from the volume, or None. Read only."""
    import modal
    vol = modal.Volume.from_name(STATE_VOLUME)
    try:
        data = b"".join(vol.read_file("%s%s.json" % (prefix, run_id)))
    except Exception:  # noqa: BLE001  (file not there yet)
        return None
    return json.loads(data.decode("utf-8"))


def cmd_start(a):
    import modal
    if list(JUDGE_DIR.glob("gemini_call_v2_*.json")) and not a.respawn:
        raise SystemExit("refusing: a gemini_call_v2_*.json record exists (a spawn may be running). Check `status`.")
    todo = []
    for jd in ORDER:
        if any((JUDGE_DIR / n).exists() for n in L1.JUDGES[jd]["outs"]):
            print("skip", jd, "(its outputs exist)")
        else:
            todo.append(jd)
    if not todo:
        raise SystemExit("nothing to do")
    jobs = build_jobs(todo)
    fn = modal.Function.from_name(J2.APP_NAME, "judge_all")
    call = fn.spawn(jobs, a.pace)
    rec = {"jobs": [{"name": j["name"], "run_id": j["run_id"], "n_texts": len(j["items"]), "wall_s": j["wall_s"]}
                    for j in jobs],
           "call_id": call.object_id, "pace_s": a.pace, "app": J2.APP_NAME,
           "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    p = JUDGE_DIR / ("gemini_call_v2_%s.json" % time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()))
    with open(p, "x", encoding="utf-8") as f:
        json.dump(rec, f, indent=1)
    print("spawned", rec["call_id"], "jobs", [j["name"] for j in jobs], "->", p.name)


def summarize(jd, state, items):
    c = J2.count_state(state, items)
    return dict(c, judge=jd, status=state.get("status"), abort=state.get("abort"), model=state.get("model"),
                transport_counts=state.get("transport_counts"), last_transport=state.get("last_transport"),
                seeded=state.get("seeded"))


def cmd_status(a):
    for jd in ORDER:
        items, _, run_id = L1.inputs_for(jd)
        st = read_state(run_id)
        if st is None:
            print(json.dumps({"judge": jd, "state": "no v2 state yet", "n_texts": len(items)}))
        else:
            print(json.dumps(summarize(jd, st, items), ensure_ascii=False))


def cmd_fetch(a):
    judges = ORDER if a.judge == "all" else [a.judge]
    calls = sorted(JUDGE_DIR.glob("gemini_call_v2_*.json"))
    rec = json.loads(calls[-1].read_text()) if calls else {}
    for jd in judges:
        L1.refuse_if_outputs_exist(jd, JUDGE_DIR)
        items, _, run_id = L1.inputs_for(jd)
        st = read_state(run_id)
        if st is None:
            print(jd, "no v2 state yet")
            continue
        c = J2.count_state(st, items)
        if c["n_pending"]:
            print(jd, "not complete, nothing written:", json.dumps(c), "status", st.get("status"))
            continue
        results = [st["done"][i["id"]] for i in items]
        res = {"model": st["model"], "model_reason": st.get("model_reason"), "n_texts": c["n_texts"],
               "n_valid": c["n_valid"], "n_invalid": c["n_invalid"], "results": results,
               "usage_total": st.get("usage"), "usage_this_invocation": None,
               "temperature_dropped": st.get("no_temp"), "key_variable_name": st.get("key_variable_name"),
               "pace_s": rec.get("pace_s")}
        meta = L1.write_outputs(res, JUDGE_DIR, {"run_id": run_id, "judge_version": "v2", "app": J2.APP_NAME,
                                                  "call_id": rec.get("call_id"), "started_utc": rec.get("started_utc"),
                                                  "transport_counts": st.get("transport_counts"),
                                                  "seeded": st.get("seeded")}, jd)
        print(json.dumps({k: meta[k] for k in ("judge", "model", "n_texts", "n_valid", "n_invalid", "share_valid")}))


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("start")
    s.add_argument("--pace", type=float, default=2.0)
    s.add_argument("--respawn", action="store_true")
    s.set_defaults(f=cmd_start)
    t = sub.add_parser("status")
    t.set_defaults(f=cmd_status)
    f = sub.add_parser("fetch")
    f.add_argument("judge", choices=ORDER + ["all"])
    f.set_defaults(f=cmd_fetch)
    a = ap.parse_args(argv)
    a.f(a)


if __name__ == "__main__":
    main()
