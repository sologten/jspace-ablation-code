"""Launch, poll and fetch Run 54 (experiments/lw600/run54_probe.py) on Modal. Stdlib + modal only (runs in the VM's mvenv). Run 49's
launcher pattern with Run 54's app, functions, calls file, results folder and limits.

Every command needs:  . $HOME/mvenv/bin/activate && export MODAL_CONFIG_PATH=<workspace>/modal.toml && cd <workspace>
  LW600_APP54=lw600-r54 LW600_T54S=900 LW600_T54P=<plan's production timeout> modal deploy experiments/lw600/run54_probe.py
  python3 experiments/lw600/run54_launch.py check
  python3 experiments/lw600/run54_launch.py spawn qwen27 smoke --deployed-timeout 900   -> qwen27/smk_r54 (function run54_smoke)
  python3 experiments/lw600/run54_launch.py fetch | partial smk_r54
  python3 experiments/lw600/run54_launch.py alpha    -> results/lw600/run54_alpha.json from the smoke result (refuses to overwrite)
  python3 experiments/lw600/run54_launch.py plan     -> projections from the smoke timings, the worst case for the largest plan, the
                                                        production timeout; one PLAN line appended to run54_calls.txt
  python3 experiments/lw600/run54_launch.py spawn qwen27 run --deployed-timeout N        -> qwen27/run_r54 (function run54)
  python3 experiments/lw600/run54_launch.py dose     -> results/lw600/run54_dose.json from the production result or its partial file
  python3 experiments/lw600/run54_launch.py status | spend
One smoke call and one production call: a second of either is refused. Production is refused without a recorded smoke call, without
results/lw600/run54_alpha.json, without a PLAN line whose worst case fits the cap, or with a deployed timeout other than the plan's.
Worst case of a call = (Modal timeout + 90 s start-up) x $0.095 per container-minute; the cap ($9.00) covers both calls.
"""
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

APP = os.environ.get("LW600_APP54", "lw600-r54")
PREFIX = "lw600-r54"
FNS = {"smoke": "run54_smoke", "run": "run54"}
STAGE_ARG = {"smoke": "smk", "run": "run"}
TAG = "_r54"
VOL = "paperA-results"
HERE = Path(__file__).resolve().parent
WS = HERE.parents[1]
CALLS = HERE / "run54_calls.txt"
RES = WS / "results" / "lw600" / "run54_parts"
SPEND = WS / "results" / "lw600" / "run54_spend.json"
ALPHA = WS / "results" / "lw600" / "run54_alpha.json"
DOSE = WS / "results" / "lw600" / "run54_dose.json"
ITEMS = HERE / "data" / "run54_items_v1.json"
RUN20B = WS / "results" / "lw600" / "run20_parts" / "qwen27_run_B.json"
KEEP = HERE / "data" / "run15_keep_items.json"
SMOKE_TIMEOUT = 900
SMOKE_LIMITS = {"t_max": 800.0, "t_hard": 820.0, "t_kill": 860.0}
STARTUP_TIMEOUT_S = 90
USD_PER_MIN = 0.095
CAP_USD = 9.0
ALPHA28 = 0.35820584602675737
PROJ_MARGIN = 1.25  # production projection per set = 1.25 x the largest smoke time of that set
# smoke-call projections per set (seconds; Run 49 / Run 44 production times of a 28-59 arm x 1.2), used only by the smoke call's guard
SMOKE_PROJ = {"a_name": 20, "a_recog": 14, "r49_word": 30, "r49_sent": 24, "r49_rep": 12, "r49_conn": 200, "r49_narr": 120, "rapm_mc": 40,
              "l4": 32, "w2": 46, "ver": 16, "a_prop": 20, "fok": 22}
STAGE2 = ["a_recog", "r49_word", "r49_sent", "r49_rep", "rapm_mc", "r49_conn", "r49_narr"]
READERS = ["l4", "w2", "ver", "a_prop", "fok"]
SEEDREP = ["r49_word", "r49_sent", "r49_rep", "a_recog", "rapm_mc"]
MAX_CALLS = {"smoke": 1, "run": 1}


def logged():
    if not CALLS.exists():
        return []
    return [(p[1], p[2]) for p in (line.split() for line in CALLS.read_text().splitlines()) if len(p) >= 3 and p[0] == "spawned"]


def plan_line():
    if not CALLS.exists():
        return None
    L = [x for x in CALLS.read_text().splitlines() if x.startswith("PLAN ")]
    return json.loads(L[-1][5:]) if L else None


def stage_of(name: str) -> str:
    return "smoke" if name.split("/", 1)[1].startswith("smk") else "run"


def worst(timeout: float) -> float:
    return (timeout + STARTUP_TIMEOUT_S) / 60 * USD_PER_MIN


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


def _vol_get(remote: str):
    with tempfile.TemporaryDirectory() as td:
        dst = Path(td) / "f.json"
        r = subprocess.run(["modal", "volume", "get", "--force", VOL, remote, str(dst)], capture_output=True, text=True)
        if r.returncode != 0 or not dst.exists():
            return None, (r.stderr or r.stdout)[-400:]
        return json.loads(dst.read_text()), None


def smoke_result():
    for n in (f"qwen27_smk{TAG}.json", f"qwen27_smk{TAG}_partial.json"):
        p = RES / n
        if p.exists():
            return json.loads(p.read_text()), n
    return None, None


def max_doses(items: dict) -> dict:
    """largest number of stage-1 doses the pre-registered rule can evaluate: ladder + both extensions + 5 steps per target"""
    out = {}
    for k, s in items["searches"].items():
        out[k] = len(s["ladder"]) + len(s["ext_hi"]) + len(s["ext_lo"]) + int(items["max_gm_steps_per_target"]) * len(s["targets"])
    return out


def make_plan() -> dict:
    d, src = smoke_result()
    if d is None:
        raise SystemExit("no smoke result (fetch or partial first)")
    r54 = d.get("r54") or {}
    if not r54.get("checks") or not all(v.get("pass") for v in r54["checks"].values()):
        raise SystemExit("the smoke call's checks did not all pass: no production plan")
    ss = r54.get("sets_seconds") or {}
    need = STAGE2 + READERS + ["a_name"]
    miss = [s for s in need if not ss.get(s)]
    if miss:
        raise SystemExit(f"the smoke call has no timing for {miss}")
    proj = {s: round(PROJ_MARGIN * max(ss[s]), 1) for s in need}
    # set-up: seconds from the container start to the first Run 54 log line (model, means, text references, Run 49's hook)
    t_setup = None
    for line in d.get("log", []):
        if "r54 calibration 48-59" in line:
            t_setup = float(line.split("]")[0].strip("[ s"))
            break
    t_setup = PROJ_MARGIN * (t_setup if t_setup is not None else 120.0)
    items = json.loads(ITEMS.read_text())
    md = max_doses(items)
    checks = 2 * proj["a_name"] + sum(proj[s] for s in ("r49_word", "r49_sent", "r49_rep")) + 2 * proj["rapm_mc"]
    arm28 = sum(proj[s] for s in STAGE2 + READERS)
    arm48 = sum(proj[s] for s in STAGE2)
    seedrep = sum(proj[s] for s in SEEDREP)

    def total(n_doses, n28, n48, n_seedrep, n_seed_names):
        return t_setup + checks + n_doses * proj["a_name"] + n_seed_names * proj["a_name"] + n28 * arm28 + n48 * arm48 + n_seedrep * seedrep

    cases = {
        "typical (ladders only + 1 step per target, 5 arms)": total(16 + 5, 4, 1, 2, 10),
        "brief's largest (34 doses, 9 arms)": total(34, 8, 1, 4, 18),
        "pre-registration's largest (every extension and 5 steps per target; 9 arms)": total(sum(md.values()), 8, 1, 4, 18),
    }
    smoke_worst = worst(SMOKE_TIMEOUT)
    allowed_T = math.floor((CAP_USD - smoke_worst) / USD_PER_MIN * 60 - STARTUP_TIMEOUT_S)
    guard = 180.0  # t_hard = T - 120 s; t_kill = T - 60 s; a further 60 s of slack
    need_max = cases["brief's largest (34 doses, 9 arms)"]
    T = int(min(allowed_T, math.ceil(cases["pre-registration's largest (every extension and 5 steps per target; 9 arms)"] + guard)))
    fits = need_max + guard <= T
    P = {"source": src, "proj": proj, "t_setup": round(t_setup, 1), "checks_s": round(checks, 1), "arm28_s": round(arm28, 1), "arm48_s": round(arm48, 1),
         "seedrep_s": round(seedrep, 1), "max_doses": md, "cases_s": {k: round(v, 1) for k, v in cases.items()}, "smoke_worst_usd": round(smoke_worst, 4),
         "allowed_timeout_s": allowed_T, "timeout_s": T, "t_hard": T - 120.0, "t_kill": T - 60.0, "worst_usd_run": round(worst(T), 4),
         "worst_usd_total": round(worst(T) + smoke_worst, 4), "fits": bool(fits and worst(T) + smoke_worst <= CAP_USD + 1e-9),
         "decided_on": "brief's largest (34 doses, 9 arms) must fit with 180 s of guard; the timeout covers the pre-registration's largest if the cap allows",
         "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    return P


def build_cfg(stage: str) -> dict:
    b20 = json.loads(RUN20B.read_text())
    keep = json.loads(KEEP.read_text())["keep_items"]
    if keep != b20["items"]["keep_items"]:
        raise SystemExit("keep list differs from Run 20 B's")
    cfg = {"tag": TAG, "parts": "B", "load_kill": 150, "text_parts": ["csub"], "hard": b20["hard"], "keep_items": keep}
    if stage == "smoke":
        cfg.update(SMOKE_LIMITS)
        cfg["proj"] = SMOKE_PROJ
    else:
        P = plan_line()
        a = json.loads(ALPHA.read_text())
        cfg.update({"t_max": P["t_hard"], "t_hard": P["t_hard"], "t_kill": P["t_kill"], "proj": P["proj"], "r54_alpha48": float(a["bands"]["48-59"]["alpha"])})
    return cfg


def dup_reason(name: str):
    if any(n == name for _, n in logged()):
        return f"{name} was already spawned (see {CALLS.name})"
    model, stage_tag = name.split("/", 1)
    if (RES / f"{model}_{stage_tag}.json").exists():
        return f"{name} already has a saved result"
    stage = stage_of(name)
    n_same = sum(1 for _, n in logged() if stage_of(n) == stage)
    if n_same >= MAX_CALLS[stage]:
        return f"the {stage} stage already has {n_same} call(s) in {CALLS.name} (at most {MAX_CALLS[stage]})"
    return None


def _spawn(model: str, stage: str, deployed: int):
    import modal

    if any(stage_of(n) == "run" for _, n in logged()):
        raise SystemExit(f"a production call is already listed in {CALLS.name}: no further spawn")
    if stage == "smoke":
        if deployed != SMOKE_TIMEOUT:
            raise SystemExit(f"--deployed-timeout {deployed} is not the smoke timeout {SMOKE_TIMEOUT}")
        if worst(SMOKE_TIMEOUT) > CAP_USD:
            raise SystemExit("smoke worst case above the cap")
    else:
        if not any(stage_of(n) == "smoke" for _, n in logged()):
            raise SystemExit("no smoke call recorded")
        if not ALPHA.exists():
            raise SystemExit(f"{ALPHA.name} does not exist (run 'alpha')")
        P = plan_line()
        if not P or not P.get("fits"):
            raise SystemExit("no PLAN line, or the plan does not fit the cap: stop and report")
        if deployed != int(P["timeout_s"]):
            raise SystemExit(f"--deployed-timeout {deployed} is not the plan's {P['timeout_s']}; redeploy")
        if P["worst_usd_total"] > CAP_USD + 1e-9:
            raise SystemExit("worst case above the cap")
    name = f"{model}/{STAGE_ARG[stage]}{TAG}"
    why = dup_reason(name)
    if why:
        raise SystemExit(why)
    cfg = build_cfg(stage)
    fn = FNS[stage]
    call = modal.Function.from_name(APP, fn).spawn(model, STAGE_ARG[stage], json.dumps(cfg))
    shown = {k: v for k, v in cfg.items() if k not in ("hard", "keep_items", "proj")}
    with open(CALLS, "a") as f:
        f.write(f"spawned {call.object_id} {name} app={APP} fn={fn} modal_timeout={deployed} cfg={json.dumps(shown, separators=(',', ':'))} "
                f"(+ hard {len(cfg['hard'])}, keep_items {len(cfg['keep_items'])}, proj {len(cfg['proj'])} sets) {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}\n")
    print(CALLS.read_text().splitlines()[-1], flush=True)


def _bill(period: str):
    r = subprocess.run(["modal", "billing", "report", "--for", period, "--json"], capture_output=True, text=True)
    try:
        return json.loads(r.stdout)
    except Exception:  # noqa: BLE001
        return []


def write_dose(d: dict, src: str) -> dict:
    r54 = d.get("r54") or {}
    st1 = r54.get("stage1") or {}
    plan = r54.get("stage2_plan")
    if plan is None:
        raise SystemExit("stage 1 is not finished in this result (no stage2_plan)")
    alpha = r54.get("alpha") or {}
    arms = {}
    for sk, s in st1.items():
        for tk, c in s["choice"].items():
            ent = {"lesion": s["lesion"], "band": s["band"], "target": tk, "target_naming": c["target"], "status": c["status"], "doses": []}
            for j, dz in enumerate(c.get("doses", [])):
                dk = str(int(dz)) if float(dz) == int(dz) else f"{float(dz):g}"
                pd = s["per_dose"][dk]
                if s["lesion"] == "RAND-NOISE":
                    spec = {"mode": "mms", "band": s["band"], "k": 10, "mu": "chat", "alpha": alpha[s["band"]] * float(dz), "seed": 0,
                            "alpha_band": alpha[s["band"]], "multiplier": float(dz),
                            "harness": f"run44_probe.A20('mms', '{s['band']}', 10, 'chat', 'B', alpha={alpha[s['band']] * float(dz)!r}); run_set(..., stream=STREAMS[set]) (seed 0)"}
                else:
                    spec = {"mode": "dis", "band": s["band"], "kd": int(dz), "mu": "chat", "seed": 0,
                            "harness": f"run44_probe.A20('dis', '{s['band']}', None, 'chat', 'B', kd={int(dz)}, seed=0); Q = qrot(BANDS['{s['band']}'], 0) passed to run_set / make_edits"}
                ent["doses"].append({"dose": dz, "arm_name": c["arm_names"][j], "naming_all": pd["all"], "naming_choose": pd["choose"], "naming_report": pd["report"],
                                     "removed_over_norm_a_name": pd["removed"], "spec": spec})
            arms[f"{sk}|{tk}"] = ent
    out = {"source": src, "written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "alpha_band": alpha, "arms": arms,
           "removed_norm_note": "removed = realised mean ||delta|| / ||h|| at step 0 over the band's layers, on the 153 naming prompts (run_set's stats)",
           "naming_note": "first word right on the 153 kept items (all), the 77-item choosing half (seed 54) and the 76 reported items",
           "seed_rule": "RAND-NOISE seed s: the stream passed to run_set raised by 10000 * s; RAND-BASIS seed s: rotation R2._rotation(D, s, layer)"}
    return out


def main(argv) -> None:
    if not argv:
        raise SystemExit(__doc__)
    c = argv[0]
    if c == "check":
        print(f"calls: {logged() or 'none'}")
        print(f"smoke: timeout {SMOKE_TIMEOUT} s, worst ${worst(SMOKE_TIMEOUT):.4f}; limits {SMOKE_LIMITS}")
        print(f"plan: {plan_line()}")
        print(f"alpha file: {ALPHA.exists()}; dose file: {DOSE.exists()}")
    elif c == "plan":
        P = make_plan()
        with open(CALLS, "a") as f:
            f.write("# worst case at $0.095 per container-minute, (Modal timeout + 90 s) per call: smoke ({} + 90) s = ${:.4f}; production ({} + 90) s = ${:.4f}; "
                    "whole run ${:.4f} <= cap ${:.2f}: {}\n".format(SMOKE_TIMEOUT, P["smoke_worst_usd"], P["timeout_s"], P["worst_usd_run"], P["worst_usd_total"],
                                                                 CAP_USD, P["worst_usd_total"] <= CAP_USD))
            f.write("# projected production seconds: " + "; ".join(f"{k}: {v:.0f}" for k, v in P["cases_s"].items()) + f" (timeout {P['timeout_s']}, fits {P['fits']})\n")
            f.write("PLAN " + json.dumps(P, separators=(",", ":")) + "\n")
        print(json.dumps(P, indent=1))
    elif c == "spawn":
        vals = {_opt(argv, "--deployed-timeout")} - {None}
        model, stage = [a for a in argv[1:] if not a.startswith("--") and a not in vals][:2]
        _spawn(model, stage, int(_opt(argv, "--deployed-timeout", "0")))
    elif c == "status":
        for fid, name in logged():
            st, res = _state(fid)
            extra = ""
            if isinstance(res, dict):
                extra = f" wall {res.get('wall_s', 0) / 60:.1f} min, r54 status {(res.get('r54') or {}).get('status')}"
            print(f"{fid} {name:16s} {st}{extra}", flush=True)
    elif c == "fetch":
        RES.mkdir(parents=True, exist_ok=True)
        for fid, name in logged():
            model, stage_tag = name.split("/", 1)
            dest = RES / f"{model}_{stage_tag}.json"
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
        stage_tag = argv[1] if len(argv) > 1 else f"run{TAG}"
        RES.mkdir(parents=True, exist_ok=True)
        d, err = _vol_get(f"lw600/run44/qwen27/{stage_tag}/results.json")
        if d is None:
            print(f"{stage_tag}: no results file yet ({err})")
            return
        k = 1
        while (RES / f"qwen27_{stage_tag}_partial{'' if k == 1 else k}.json").exists():
            k += 1
        dst = RES / f"qwen27_{stage_tag}_partial{'' if k == 1 else k}.json"
        dst.write_text(json.dumps(d))
        print(f"wrote {dst.name}: wall {d.get('wall_s', 0) / 60:.1f} min, done {d.get('done')}, r54 status {(d.get('r54') or {}).get('status')}")
        for line in d.get("log", [])[-16:]:
            print("  " + line[:300])
    elif c == "alpha":
        if ALPHA.exists():
            raise SystemExit(f"{ALPHA.name} exists already")
        d, src = smoke_result()
        cal = (d or {}).get("r54", {}).get("calibration_48_59")
        if not cal:
            raise SystemExit("no calibration in the smoke result")
        out = {"bands": {"28-59": {"alpha": ALPHA28, "source": "results/lw600/run49_alpha.json (Run 49's calibration against HEAVY)"},
                         "48-59": {"alpha": cal["alpha"], "ratio_late": cal["ratio_late"], "ratio_noise": cal["ratio_noise"], "rel": cal["rel"],
                                   "within_tol": cal["within_tol"], "trials": cal["trials"], "late": cal.get("late")}},
               "k": 10, "mu": "chat",
               "how": ("run49_probe's calibration rule (lesion_formats.calibrate's logic) in the Run 54 smoke call: realised mean ||delta||/||h|| "
                       "(step-free forward pass, every real position, mean over the band's layers, prompt-weighted) on Run 20's 100 chat-wrapped "
                       "neutral texts (csub); LATE = jin 48-59 k10 chat means; RAND-NOISE = mms 48-59 k10 chat means (run44_probe._mms_edit_u); "
                       f"alpha 0.35 and 0.6, then log-log secant steps until within {cal['tol']} (relative); the closest trial kept"),
               "source": f"results/lw600/run54_parts/{src}"}
        ALPHA.write_text(json.dumps(out, indent=1))
        print(json.dumps({k: v for k, v in out.items()}, indent=1)[:3000])
    elif c == "dose":
        if DOSE.exists():
            raise SystemExit(f"{DOSE.name} exists already (not overwritten)")
        src = None
        for n in sorted(RES.glob(f"qwen27_run{TAG}*.json"), key=lambda p: p.stat().st_mtime, reverse=True):
            dd = json.loads(n.read_text())
            if (dd.get("r54") or {}).get("stage2_plan") is not None:
                src = n
                break
        if src is None:
            raise SystemExit("no production result with stage 1 finished (run 'partial' first)")
        out = write_dose(dd, f"results/lw600/run54_parts/{src.name}")
        DOSE.write_text(json.dumps(out, indent=1))
        print(json.dumps(out, indent=1)[:4000])
    elif c == "spend":
        rows = _bill("today") + _bill("yesterday")
        rr = [x for x in rows if str(x.get("description", "")) == PREFIX]
        tot = sum(float(x["cost"]) for x in rr)
        before = not any(stage_of(n) == "run" for _, n in logged())
        print(f"Run 54 ({PREFIX}) billed ${tot:.4f} (today + yesterday UTC); before production: {before}")
        k = 1
        while (SPEND.parent / f"{SPEND.stem}{'' if k == 1 else f'_{k}'}.json").exists():
            k += 1
        dst = SPEND.parent / f"{SPEND.stem}{'' if k == 1 else f'_{k}'}.json"  # a new file per check (no file is overwritten)
        dst.write_text(json.dumps({"source": f"modal billing report --for today/yesterday --json, the app {PREFIX}", "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                                   "run54_usd": tot, "before_production": before, "rows": rr}, indent=1))
        print(f"wrote {dst.name}")
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
