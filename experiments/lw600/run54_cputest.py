"""Run 54 CPU test (no GPU, no Modal call). /usr/bin/python3 experiments/lw600/run54_cputest.py
Covers: the data file (half split, targets, ladders and extensions equal to the pre-registration, the Run 49 texts re-rated); the pure dose
search (ladder, extensions up and down, geometric-mean steps per target, the 0.08 stop, the 0.10 acceptance, BRACKETED, NOT FOUND, whole
numbers for RAND-BASIS) and the stage-2 plan; the container flow r54_main on mocks of the harness's closures (run_set, text_eval, qrot) and
of Run 50b's game runner: smoke (calibration of 48-59, every check, timing arms, the full arm), production (checks, stage 1, seeds, stage 2,
seed repeats, saved results), the mechanical stop when a reference differs, the time guard; the arm specs (seed rule, names, alpha x dose);
the analysis on the mocked production result with the real Run 49 records (labels PENDING without judges; blind files and key; judges'
files then fill Reading 1, 2 and 3; nothing is overwritten); the launcher's plan arithmetic and dose file.
"""
import json
import math
import random
import shutil
import sys
import tempfile
import time
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
WS = HERE.parents[1]
sys.path.insert(0, str(HERE))
if "torch" not in sys.modules:
    try:
        import torch  # noqa: F401
    except ImportError:
        sys.modules["torch"] = types.SimpleNamespace(cuda=types.SimpleNamespace(empty_cache=lambda: None))
import run54_probe as PR  # noqa: E402

PR.R49.install(False, PR.ALPHA28)  # what _run54 does first in the container

FAILS = []


def check(cond, msg):
    print(("ok   " if cond else "FAIL ") + msg)
    if not cond:
        FAILS.append(msg)


# ------------------------------------------------------------------------------------------------ data file
IT = json.loads((HERE / "data" / "run54_items_v1.json").read_text())
REF = json.loads((HERE / "data" / "run54_refs_v1.json").read_text())
P = (WS / "LW600_prereg_run54.md").read_text()
keep = IT["keep_items"]
check(len(keep) == 153 and len(IT["half_choose_items"]) == 77 and len(IT["half_report_items"]) == 76, "153 items, 77 choose, 76 report")
check(sorted(IT["half_choose_items"] + IT["half_report_items"]) == sorted(keep) and not set(IT["half_choose_items"]) & set(IT["half_report_items"]), "halves partition the keep list")
check(abs(IT["targets"]["mean_28_59"]["value"] - 0.484) < 0.0005 and abs(IT["targets"]["mean_48_59"]["value"] - 0.719) < 0.0005
      and abs(IT["targets"]["zero_28_59"]["value"] - 0.268) < 0.0005, "targets equal the prereg's 0.484, 0.719, 0.268")
S_ = IT["searches"]
check(S_["N28"]["ladder"] == [2, 4, 8, 16, 32] and S_["N48"]["ladder"] == [2, 4, 8, 16, 32] and S_["B28"]["ladder"] == [16, 24, 32, 48, 64, 96], "ladders")
check(S_["N28"]["ext_hi"] == [64, 128] and S_["N28"]["ext_lo"] == [1.41, 1] and S_["B28"]["ext_hi"] == [144, 216] and S_["B28"]["ext_lo"] == [12, 8], "extensions")
check("multipliers 2, 4, 8, 16 and 32" in P and "k of 16, 24, 32, 48, 64 and 96" in P and "RAND-NOISE 64 and 128. RAND-BASIS 144 and 216" in P
      and "RAND-NOISE 1.41 and 1. RAND-BASIS 12 and 8" in P, "ladders and extensions as written in the prereg")
check(IT["tol_step"] == 0.08 and IT["tol_accept"] == 0.10 and IT["max_gm_steps_per_target"] == 5 and "within 0.08" in P and "within 0.10" in P, "tolerances")
check(S_["N28"]["targets"] == ["mean_28_59", "zero_28_59"] and S_["B28"]["targets"] == ["mean_28_59", "zero_28_59"] and S_["N48"]["targets"] == ["mean_48_59"], "targets per search")
rr = IT["judge_rerate"]
check(len(rr["HEAVY"]) == 22 and len(rr["LATE"]) == 22 and len(rr["HEAVY-ZERO"]) == 22 and len(rr["INTACT"]) == 11 and set(rr["INTACT"]) <= set(rr["HEAVY"]), "77 Run 49 texts re-rated")
check(len(REF["naming"]["CONTROL_r49"]) == 153 and len(REF["naming"]["HEAVY_r49"]) == 153 and len(REF["naming"]["dis8_r24"]) == 153
      and abs(sum(v["correct"] for v in REF["naming"]["dis16_r24"].values()) / 153 - 0.882) < 0.001
      and abs(sum(v["correct"] for v in REF["naming"]["HEAVY_r49"].values()) / 153 - 0.484) < 0.001
      and sum(v["correct"] for v in REF["naming"]["CONTROL_r49"].values()) == 153, "reference naming records (Run 49 CONTROL 1.000, HEAVY 0.484, Run 24 k16 0.882)")
check(REF["matrices"]["INTACT"]["n_correct"] == 21 and REF["matrices"]["HEAVY"]["n_correct"] == 21 and len(REF["matrices"]["HEAVY"]["per_item"]) == 30, "matrices refs 21/30 each")
check(all(len(REF["short"][s]) == 30 for s in ("r49_word", "r49_sent", "r49_rep")), "short-subtest refs 30 each")

# ------------------------------------------------------------------------------------------------ pure search
def curve(d0, p):
    return lambda d: 1.0 / (1.0 + (float(d) / d0) ** p)


TV = {k: v["value"] for k, v in IT["targets"].items()}
r = PR.search(S_["N28"], {"mean_28_59": TV["mean_28_59"], "zero_28_59": TV["zero_28_59"]}, curve(10, 2), 0.08, 0.10, 5)
check(r["order"][:5] == ["2", "4", "8", "16", "32"] and r["choice"]["mean_28_59"]["status"] == "MATCHED" and r["choice"]["zero_28_59"]["status"] == "MATCHED", f"N28 smooth curve: {r['order']}")
check(abs(r["choice"]["mean_28_59"]["naming"] - TV["mean_28_59"]) <= 0.08 + 1e-9, "mean target reached within 0.08 by the geometric-mean step")
check("11.3137" in r["order"], "geometric mean of 8 and 16 rounded to 4 decimals")
r = PR.search(S_["N28"], {"mean_28_59": TV["mean_28_59"]}, curve(200, 2), 0.08, 0.10, 5)
check(r["order"][5:7] == ["64", "128"], f"every ladder dose above target + 0.08 -> 64 and 128 added: {r['order']}")
r = PR.search(S_["N28"], {"mean_28_59": TV["mean_28_59"]}, curve(0.8, 2), 0.08, 0.10, 5)
check(r["order"][5:7] == ["1.41", "1"], f"lowest dose below target - 0.08 -> 1.41 and 1 added: {r['order']}")
r = PR.search(S_["B28"], {"mean_28_59": TV["mean_28_59"], "zero_28_59": TV["zero_28_59"]}, curve(40, 3), 0.08, 0.10, 5)
check(all(float(x) == int(float(x)) for x in r["order"]), f"RAND-BASIS doses are whole numbers: {r['order']}")
step = lambda d: 0.95 if d < 30 else 0.05  # noqa: E731
r = PR.search(S_["B28"], {"mean_28_59": TV["mean_28_59"]}, step, 0.08, 0.10, 5)
c = r["choice"]["mean_28_59"]
check(c["status"] == "BRACKETED" and c["doses"] == [29, 30], f"a cliff gives BRACKETED with the bracketing doses: {c} order {r['order']}")
check(sum(1 for x in r["log"] if "geometric" in x["why"]) <= 6, "at most five geometric-mean steps per target (plus the stop record)")
r = PR.search(S_["B28"], {"mean_28_59": TV["mean_28_59"]}, lambda d: 0.99, 0.08, 0.10, 5)
check(r["choice"]["mean_28_59"]["status"] == "NOT FOUND" and r["order"][-2:] == ["144", "216"], "flat curve: extension, then NOT FOUND")
plan = PR.stage2_plan({"N28": {"lesion": "RAND-NOISE", "band": "28-59", "choice": {"mean_28_59": {"status": "MATCHED", "dose": 8.0, "doses": [8.0]},
                                                                                  "zero_28_59": {"status": "BRACKETED", "doses": [16.0, 32.0]}}},
                       "B28": {"lesion": "RAND-BASIS", "band": "28-59", "choice": {"mean_28_59": {"status": "NOT FOUND", "doses": []},
                                                                                  "zero_28_59": {"status": "MATCHED", "dose": 96, "doses": [96]}}},
                       "N48": {"lesion": "RAND-NOISE", "band": "48-59", "choice": {"mean_48_59": {"status": "BRACKETED", "doses": [4.0, 8.0]}}}})
check([(p[0], p[5]) for p in plan] == [("N28M", 8.0), ("N28Z", 16.0), ("B28Z", 96), ("N28Z", 32.0)], f"stage-2 plan order; N48 BRACKETED and NOT FOUND get none: {plan}")

# ------------------------------------------------------------------------------------------------ arm specs
a = PR.arm_noise("28-59", 8, PR.ALPHA28)
check(a["mode"] == "mms" and a["k"] == 10 and a["mu"] == "chat" and abs(a["alpha"] - 8 * PR.ALPHA28) < 1e-12 and a["name"] == "r54|N|28-59|m8", "noise arm spec")
check(PR.arm_noise("28-59", 1, PR.ALPHA28)["alpha"] == PR.ALPHA28, "multiplier 1 = Run 49's CONTROL alpha exactly")
b = PR.arm_basis("28-59", 48, 1)
check(b["mode"] == "dis" and b["kd"] == 48 and b["seed"] == 1 and b["name"] == "r54|B|28-59|k48|s1", "basis arm spec, seed 1 = rotation seed 1")
check(PR.anchor("DIS8")["name"] == "dis|29-59|kd8|chat" and PR.anchor("HEAVY")["name"] == "jin|28-59|k10|chat" and PR.anchor("INTACT")["name"] == "clean", "anchor names equal the reference runs'")

# ------------------------------------------------------------------------------------------------ mocks of the harness
D49 = json.loads((WS / "results" / "lw600" / "run49_parts" / "qwen27_run_r49.json").read_text())
NAMES = json.loads((HERE / "data" / "anomia_items_v1.json").read_text())["items"]
KEEP = set(keep)


_real = sys.modules.get("modal")
sys.modules["modal"] = None
import lesion_anomia as LAN  # noqa: E402
if _real is not None:
    sys.modules["modal"] = _real
else:
    sys.modules.pop("modal", None)


def hval(*xs):
    return random.Random("|".join(map(str, xs))).random()


class Mock:
    def __init__(self, ref, proj=None, t_hard=1e9, cfg_extra=None, slow=0.0, t_back=0.0):
        self.calls = []
        self.ref = ref
        A = D49["anomia"]
        sets = {}
        for sn in ("a_name", "a_recog", "a_prop", "fok", "w2", "l4", "ver", "r49_conn", "r49_word", "r49_sent", "r49_rep", "r49_narr"):
            src = A[sn]
            les = src.get("les_idx") or list(range(len(src["rows"])))
            mx = 6 if sn in ("a_name", "w2") else (1 if not sn.startswith("r49") else 40)
            sets[sn] = {"rows": src["rows"], "les_idx": les, "max_new": mx, "prompts": [""] * len(src["rows"])}
        self.aset = sets
        self.result = {"anomia": {sn: {"rows": s["rows"], "conds": {}, "les_idx": s["les_idx"]} for sn, s in sets.items()}, "removed": {}, "seconds": {},
                       "arm_specs": {}, "log": []}
        self.cfg = {"t_hard": t_hard, "proj": proj or {}, "r54_alpha48": 0.5}
        self.cfg.update(cfg_extra or {})
        self.slow = slow
        self.t0 = time.time() - t_back

    def p_of(self, a, stream):
        if a["mode"] == "mms":
            m = a["alpha"] / (PR.ALPHA28 if a["band"] == "28-59" else 0.5)
            return 1 / (1 + (m / (9.0 if a["band"] == "28-59" else 20.0)) ** 2), m
        if a["mode"] == "dis":
            return 1 / (1 + (a["kd"] / 60.0) ** 3), a["kd"] / 100
        return 0.5, 1.0

    def run_set(self, a, sn, S, stream, Q=None, pst=None):
        self.calls.append((a["name"], sn, stream, None if Q is None else Q.get("seed")))
        if self.slow:
            self.t0 -= self.slow
        out = {}
        nm = a["name"]
        refkey = {"r54|N|28-59|m1": "CONTROL_r49", "jin|28-59|k10|chat": "HEAVY_r49", "dis|29-59|kd8|chat": "dis8_r24", "dis|29-59|kd16|chat": "dis16_r24"}.get(nm)
        p, m = self.p_of(a, stream)
        for j in S["les_idx"]:
            r = S["rows"][j]
            if sn == "a_name":
                it = NAMES[r["item"]]
                if refkey and refkey in self.ref["naming"]:
                    rf = self.ref["naming"][refkey][str(j)]
                    out[j] = {"text": rf["text"], "_correct": rf["correct"]}
                else:
                    ok = hval(nm, j, stream) < p
                    out[j] = {"text": it["name"].capitalize() if ok else "Thing", "_correct": int(ok)}
            elif sn.startswith("r49"):
                if nm == "jin|28-59|k10|chat" and sn in self.ref["short"]:
                    t = self.ref["short"][sn][str(j)]
                elif sn in ("r49_conn", "r49_narr"):
                    t = " ".join(["The"] + ["word"] * int(20 + 60 * p) + ["."]) * 2
                elif sn == "r49_word":
                    t = r["expected"] if hval(nm, j) < 0.5 + p / 2 else "x"
                elif sn == "r49_sent":
                    t = r["expected"].capitalize() + "."
                else:
                    t = r["item"]
                out[j] = {"text_raw": t, "n_new": 10, "stop": "eos", "text": t.strip()}
            elif sn in ("a_recog", "a_prop"):
                out[j] = {"z": (1 if r["order"] == 0 else -1) * (2.0 if hval(nm, sn, j) < 0.95 else -1.0), "mass": 0.99}
            elif sn == "fok":
                out[j] = {"z": (1 if r["kind"] == "real" else -1) * (1 if r["order"] == 0 else -1) * (1 + hval(nm, j)), "mass": 0.99}
            elif sn == "w2":
                it = NAMES[r["item"]]
                out[j] = {"text": it["name"]}
            elif sn == "l4":
                out[j] = {"l": [5.0 if x == r["name_at"] else 1.0 for x in range(4)], "mass": 0.99}
            elif sn == "ver":
                out[j] = {"y": 2.0 if r["kind"] == "name" else -2.0, "mass": 0.99}
        return out, 0.04 * m

    def text_eval(self, a, part, Q=None):
        if a["mode"] == "jin":
            return {"removed": 0.0611, "flip": 0.1, "kl": 0.2}
        return {"removed": 0.13 * a["alpha"] ** 0.97, "flip": 0.01, "kl": 0.01}

    def loc(self):
        R5 = LAN  # lesion_anomia's own first_word and name_correct (pure functions)
        R2 = types.SimpleNamespace(_single_ids=lambda lm, xs: [1], EK=10)
        res = self.result
        return {"lm": object(), "tok": object(), "aset": self.aset, "result": res, "cfg": self.cfg, "run_set": self.run_set, "make_edits": lambda *a, **k: [],
                "text_eval": self.text_eval, "qrot": lambda layers, seed=0: {"seed": seed}, "log": lambda m: res["log"].append(m), "save": lambda: None,
                "R2": R2, "R5": R5, "C": None, "t_start": self.t0, "items": NAMES, "eos": {0}, "batch_of": None, "arms": []}


def fake_suite():
    PR.P50.load_suite = lambda repo: {"stubs": [], "loaded_hashes": {}}
    PR.P50.make_wrapper = lambda S, ref: None
    REFM = REF["matrices"]

    def run_game(S, ref, eng, test, s, scratch, eval_data=None, deadline=None, **kw):
        eng.new_game(deadline, PR.P50.STREAM[test])
        nm = eng.a["name"]
        if nm == "clean":
            pi, ch = REFM["INTACT"]["per_item"], REFM["INTACT"]["choice_per_turn"]
        elif nm == "jin|28-59|k10|chat":
            pi, ch = REFM["HEAVY"]["per_item"], REFM["HEAVY"]["choice_per_turn"]
        else:
            pi = [int(hval(nm, i, eng.stream) < 0.6) for i in range(30)]
            ch = list(pi)
        return {"test": test, "arm": nm, "s": s, "seed": 5000, "mode": "forced", "seconds": 1.0, "turns": [{"i": 0, "n_prompt": 5, "n_new": 1, "stop": "forced", "text": "<answer>1</answer>"}],
                "engine_errors": [], "timeguard": False, "exception": None, "cache_misses": 0, "cache_left": 0, "status": "done", "reason": None,
                "metrics": {"per_item": pi, "n_correct": sum(pi), "choice_per_turn": ch, "choice_correct": sum(ch)}, "files": {"x": 1}, "stdout_tail": "x"}

    PR.P50B.run_game = run_game


fake_suite()


def with_ref(ref_obj, fn):
    td = Path(tempfile.mkdtemp())
    (td / "refs.json").write_text(json.dumps(ref_obj))
    old = (PR.ITEMS54, PR.REFS54)
    PR.ITEMS54, PR.REFS54 = str(HERE / "data" / "run54_items_v1.json"), str(td / "refs.json")
    try:
        return fn()
    finally:
        PR.ITEMS54, PR.REFS54 = old
        shutil.rmtree(td)


# ---- smoke flow
M = Mock(REF)
with_ref(REF, lambda: PR.r54_main(M.loc(), True))
r54 = M.result["r54"]
cal = r54.get("calibration_48_59") or {}
check(cal.get("within_tol") is True and len(cal["trials"]) >= 3, f"smoke: 48-59 calibration converges ({cal.get('alpha')}, rel {cal.get('rel')})")
check(r54["status"] == "smoke complete" and all(v["pass"] for v in r54["checks"].values()) and len(r54["checks"]) == 9, f"smoke: nine checks pass ({list(r54['checks'])})")
names_run = [c[0] for c in M.calls]
check("dis|29-59|kd8|chat" in names_run and "dis|29-59|kd16|chat" in names_run and "r54|B|28-59|k216" in names_run and "r54|N|48-59|m8" in names_run,
      "smoke: Run 24 checks and timing arms")
full_sets = sorted({c[1] for c in M.calls if c[0] == "r54|N|28-59|m8"})
check(full_sets == sorted(["a_name", "a_recog", "r49_word", "r49_sent", "r49_rep", "r49_conn", "r49_narr", "l4", "w2", "ver", "a_prop", "fok"])
      and "r54|N|28-59|m8" in r54["rapm"], f"smoke: full stage-2 arm with every set and the matrices ({full_sets})")
check([c[3] for c in M.calls if c[0] == "dis|29-59|kd8|chat"] == [0], "smoke: RAND-BASIS checks use rotation seed 0")

# ---- production flow
proj = {s: 10.0 for s in ["a_name", "a_recog", "r49_word", "r49_sent", "r49_rep", "r49_conn", "r49_narr", "rapm_mc", "l4", "w2", "ver", "a_prop", "fok"]}
M = Mock(REF, proj=proj)
with_ref(REF, lambda: PR.r54_main(M.loc(), False))
r54 = M.result["r54"]
check(r54["status"] == "complete" and all(v["pass"] for v in r54["checks"].values()) and len(r54["checks"]) == 7, f"production: status {r54['status']}, 7 checks pass")
st1 = r54["stage1"]
check(set(st1) == {"N28", "B28", "N48"} and all(s["status"] == "complete" for s in st1.values()), "production: three searches")
for sk, s in st1.items():
    for tk, c in s["choice"].items():
        check(c["status"] in ("MATCHED", "BRACKETED", "NOT FOUND"), f"  {sk} {tk}: {c['status']} doses {c.get('doses')} naming {c.get('naming')} target {c['target']:.3f}")
n28 = st1["N28"]
chosen = n28["choice"]["mean_28_59"]
check(chosen["status"] == "MATCHED" and abs(chosen["naming"] - TV["mean_28_59"]) <= 0.10, "N28 mean target matched within 0.10 on the choosing half")
check(all(set(v) >= {"all", "choose", "report", "removed", "alpha"} for v in n28["per_dose"].values()), "per-dose records: naming (all, halves), removed, alpha")
check(abs(n28["per_dose"]["8"]["alpha"] - 8 * PR.ALPHA28) < 1e-12, "dose 8 alpha = 8 x Run 49's alpha")
plan = r54["stage2_plan"]
check([p["key"] for p in plan][:5] == ["N28M", "B28M", "N28Z", "B28Z", "N48M"] or len(plan) >= 4, f"plan {[(p['key'], p['status'], p['dose']) for p in plan]}")
for p in plan:
    nm = p["arm"]
    done = {c[1] for c in M.calls if c[0] == nm}
    want = {"a_name", "a_recog", "r49_word", "r49_sent", "r49_rep", "r49_conn", "r49_narr"} | ({"l4", "w2", "ver", "a_prop", "fok"} if p["band"] == "28-59" else set())
    check(done == want and nm in r54["rapm"], f"stage 2 {p['key']} {nm}: sets {sorted(done)}")
    seeds = [c for c in M.calls if c[0] in (nm + "|s1", nm + "|s2") and c[1] == "a_name"]
    check(len(seeds) == 2, f"  naming with seeds 1 and 2 at {nm}")
    if p["lesion"] == "RAND-NOISE":
        st = sorted({c[2] for c in M.calls if c[0] == nm + "|s1"})
        check(all(x >= 10000 for x in st) and r54["rapm"].get(nm + "|s1", {"stream": 10152})["stream"] in (10152,), f"  noise seed 1: streams +10000 ({st})")
    else:
        check({c[3] for c in M.calls if c[0] == nm + "|s1"} == {1} and {c[3] for c in M.calls if c[0] == nm + "|s2"} == {2}, "  basis seeds 1, 2: rotations 1, 2")
    if p["band"] == "28-59" and p["target"] == "mean_28_59":
        sr = {c[1] for c in M.calls if c[0] == nm + "|s1"}
        check(sr == {"a_name", "r49_word", "r49_sent", "r49_rep", "a_recog"} and nm + "|s1" in r54["rapm"], f"  seed repeat of {nm}: {sorted(sr)} + matrices")
check(all(not str(k).startswith("files") for v in r54["rapm"].values() for k in v), "matrices records carry no suite files")
check(sum(1 for c in M.calls if c[0] == "r54|N|28-59|m1" and c[1] == "a_name") == 1, "multiplier 1 is run once (check and dose)")
RESULT = json.loads(json.dumps(M.result))
RESULT.update({"r49_zipf": {}, "wall_s": 1.0, "stage": "run"})

# ---- mechanical stop
bad = json.loads(json.dumps(REF))
bad["naming"]["HEAVY_r49"]["0"]["correct"] = 1 - bad["naming"]["HEAVY_r49"]["0"]["correct"]
M = Mock(REF, proj=proj)
with_ref(bad, lambda: PR.r54_main(M.loc(), False))
r54 = M.result["r54"]
check(r54["status"].startswith("mechanical stop") and "stage1" not in r54 and not any(c[0].startswith("r54|B") for c in M.calls), f"a differing reference stops the container: {r54['status']}")

# ---- time guard: stage 2 arms that do not fit are not started; stage 1 finishes
M = Mock(REF, proj=dict(proj, r49_conn=1e6), t_hard=5000)
with_ref(REF, lambda: PR.r54_main(M.loc(), False))
r54 = M.result["r54"]
check("stage1" in r54 and r54["status"].startswith("partial") and all(s[1] == "arm" for s in r54["skipped"] if "|s" not in s[0]) and r54["skipped"],
      f"time guard skips stage-2 arms after a finished stage 1 ({len(r54['skipped'])} skips)")
M = Mock(REF, proj=proj, t_hard=50, t_back=100)
with_ref(REF, lambda: PR.r54_main(M.loc(), False))
check(M.result["r54"]["status"].startswith("partial: stage 1 stopped"), f"past t_hard during stage 1: {M.result['r54']['status']}")

# ------------------------------------------------------------------------------------------------ analysis on the mocked production result
import run54_analyze as AZ  # noqa: E402

td = Path(tempfile.mkdtemp())
src = td / "qwen27_run_r54.json"
src.write_text(json.dumps(RESULT))
jd, pd = td / "judge", td / "private"
S = AZ.analyze(src, td / "sum", jdir=jd, pdir=pd)
check(S["checks_pass"] and S["blind"].get("written") is True, f"analysis: checks pass, blind written {S['blind']}")
n_arms = len({p["arm"] for p in RESULT["r54"]["stage2_plan"]})
txt = [json.loads(x) for x in (jd / "texts_blind.jsonl").read_text().splitlines()]
check(len(txt) == 22 * n_arms + 77 and len({t["id"] for t in txt}) == len(txt) and all(set(t) == {"id", "prompt", "text"} for t in txt), f"texts_blind: {len(txt)} texts, fields")
key = json.loads((pd / "key.json").read_text())
check(sum(1 for v in key["texts"].values() if v["source"] == "run49") == 77 and sum(1 for v in key["texts"].values() if v["arm"] == "INTACT") == 11, "77 Run 49 texts, 11 INTACT")
pm = (jd / "patients_blind.md").read_text()
check(pm.count("## Patient R") == n_arms + 3 and "Run 54" not in pm and "HEAVY" not in pm and "r54|" not in pm, "patients_blind: arms + 3 records, no arm names")
ne = [json.loads(x) for x in (jd / "naming_errors_blind.jsonl").read_text().splitlines()]
n_heavy_err = 153 - 74
check(len(ne) >= n_heavy_err and all(set(x) == {"id", "description", "target", "reply"} for x in ne)
      and sum(1 for v in key["naming_errors"].values() if v["arm"] == "HEAVY") == n_heavy_err, f"naming errors: {len(ne)} (HEAVY {n_heavy_err})")
check(all(v["label"].startswith("PENDING") or v["label"] in ("DIFFERENT PROFILE", "INCOMPLETE (battery not complete)") for v in S["reading1"].values()),
      f"without judges Reading 1 is PENDING unless two dimensions are already worse: {[v['label'] for v in S['reading1'].values()]}")
check(S["reading2"].startswith("PENDING") and S["reading3"].startswith("PENDING"), "Readings 2 and 3 PENDING")
mt = (jd / "texts_blind.jsonl").stat().st_mtime
S2 = AZ.analyze(src, td / "sum2", jdir=jd, pdir=pd)
check(S2["blind"]["written"] is False and (jd / "texts_blind.jsonl").stat().st_mtime == mt, "blind files are never overwritten")
# judges' files
for j in AZ.CLAUDE:
    (jd / f"ratings_{j}.json").write_text(json.dumps([{"id": t, "features": {k: int(v["arm"] == "N28M" and k == "overall_communication_impairment") for k in AZ.AN.FEATURES}}
                                                      for t, v in key["texts"].items()]))
    (jd / f"patients_{j}.json").write_text(json.dumps([{"patient": c_, "label": "anomic"} for c_ in key["patients"]]))
for n_, cd in (("A", "semantic"), ("B", "semantic"), ("tiebreak", "description")):
    (jd / f"naming_codes_{n_}.json").write_text(json.dumps([{"id": i, "code": cd if key["naming_errors"][i]["arm"] != "HEAVY" else "unrelated"} for i in key["naming_errors"]]))
S3 = AZ.analyze(src, td / "sum3", jdir=jd, pdir=pd)
r1 = S3["reading1"]
check(all(not v["label"].startswith("PENDING") for v in r1.values()), f"with judges Reading 1 is decided: {[(k, v['label']) for k, v in r1.items()]}")
if "N28M" in r1:
    check(r1["N28M"]["dims"]["oci"] is True, "N28M: 22 more texts with overall impairment -> dimension worse")
check(isinstance(S3["reading2"], dict) and all(v["label"] == "DIFFERENT IN KIND" for v in S3["reading2"]["diff"].values()), f"Reading 2 with codes: {S3['reading2'] if isinstance(S3['reading2'], str) else S3['reading2']['diff']}")
check(isinstance(S3["reading3"], dict) and all(v["majority"] == "anomic" for v in S3["reading3"].values()), "Reading 3 majority labels")
check("READING 1" in (td / "sum3.txt").read_text(), "report text written")
# reading1 rule on hand-made profiles
G = {"rep": 0.80, "word": 0.80, "sent": 0.77, "recog": 0.99, "matrices": {"suite": 21}, "median_words": 80, "median_wps": 20, "n_texts": 22}
Jr = {"rep": 1.00, "word": 0.97, "sent": 0.77, "recog": 0.993, "matrices": {"suite": 21}, "median_words": 78, "median_wps": 25, "n_texts": 22}
z = {k: 0 for k in AZ.AN.FEATURES}
x = AZ.reading1(G, Jr, 88, z, z)
check(x["label"] == "DIFFERENT PROFILE" and x["dims"]["rep"] and x["dims"]["word"], "rule: two dimensions -> DIFFERENT PROFILE")
x = AZ.reading1(dict(G, word=0.95), Jr, 88, z, z)
check(x["label"] == "PARTLY DIFFERENT", "rule: one dimension -> PARTLY DIFFERENT")
x = AZ.reading1(dict(G, word=0.95, rep=0.9), Jr, 88, z, z)
check(x["label"] == "SAME PROFILE", "rule: none -> SAME PROFILE (0.10 below on repetition is not 0.15)")
x = AZ.reading1(dict(G, word=0.95, rep=0.9, matrices={"suite": 17}), Jr, 88, z, z)
check(x["label"] == "PARTLY DIFFERENT" and x["dims"]["matrices"], "rule: matrices 4 of 30 lower counts")
x = AZ.reading1(dict(G, word=0.95, rep=0.9, median_words=40), Jr, 88, z, z)
check(x["dims"]["fluency"] is True, "rule: median text under half of INTACT's -> fluency dimension worse")
check(AZ.label_with_note({"label": "SAME PROFILE"}, 0.06) == "SAME PROFILE (note: the generic lesion was the less damaged)"
      and AZ.label_with_note({"label": "DIFFERENT PROFILE"}, -0.06).endswith("more damaged)"), "notes on the naming gap")
o = AZ.overlap({1, 2, 3, 4}, {3, 4, 5, 6}, 10)
check(o["overlap"] == 2 and abs(o["expected"] - 1.6) < 1e-9 and 0 < o["p_upper"] < 1, "overlap and hypergeometric expectation")
shutil.rmtree(td)

# ------------------------------------------------------------------------------------------------ launcher
import run54_launch as LA  # noqa: E402

td = Path(tempfile.mkdtemp())
LA.RES, LA.CALLS, LA.DOSE = td, td / "calls.txt", td / "dose.json"
sm = {"r54": {"checks": {"x": {"pass": True}}, "sets_seconds": {s: [20.0] for s in proj}}, "log": ["[  100.0s] r54 calibration 48-59: LATE"]}
(td / "qwen27_smk_r54.json").write_text(json.dumps(sm))
Pl = LA.make_plan()
check(Pl["proj"]["a_name"] == 25.0 and Pl["t_setup"] == 125.0, "plan: projections = 1.25 x smoke seconds; set-up from the log")
check(abs(Pl["smoke_worst_usd"] - (900 + 90) / 60 * 0.095) < 1e-9 and Pl["worst_usd_total"] <= 9.0 + 1e-9 and Pl["timeout_s"] <= Pl["allowed_timeout_s"], f"plan: worst case within the cap ({Pl['worst_usd_total']})")
check(LA.max_doses(IT) == {"N28": 5 + 2 + 2 + 10, "N48": 5 + 2 + 2 + 5, "B28": 6 + 2 + 2 + 10}, f"largest stage-1 dose counts {LA.max_doses(IT)}")
sm2 = {"r54": {"checks": {"x": {"pass": True}}, "sets_seconds": {s: [200.0] for s in proj}}, "log": []}
(td / "qwen27_smk_r54.json").write_text(json.dumps(sm2))
check(LA.make_plan()["fits"] is False, "plan: slow timings -> does not fit (production refused)")
dz = LA.write_dose(RESULT, "x")
check(all(e["doses"] or e["status"] != "MATCHED" for e in dz["arms"].values()) and any(e["doses"] and "harness" in e["doses"][0]["spec"] for e in dz["arms"].values()),
      "dose file: chosen doses with harness specs")
shutil.rmtree(td)

print(f"\n{len(FAILS)} failure(s)")
sys.exit(1 if FAILS else 0)
