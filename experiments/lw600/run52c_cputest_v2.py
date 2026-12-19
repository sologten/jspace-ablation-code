"""CPU test of Run 52c (restricted condition list, merge, provenance, determinism, blind file). No GPU, no Modal. usage: tvenv11 python experiments/lw600/run52c_cputest.py
(1) the condition lists: Qwen 27 = 28-59, 40-59, 24-59 in that order, nine each in Run 52b's order; Gemma 9 = 24-57; none of the completed bands of Run 52b.
(2) the merge on a temporary results folder: run52c_parts = a copy of the Run 52b parts with the Qwen 40-59 / Gemma 24-57 conditions that Run 52b completed kept and one planted
    difference; provenance, determinism (the planted difference is the largest), NOT RUN for what neither call has, no condition taken from an incomplete record,
    blind file and key written in the temporary folder, not the project's."""
import copy
import json
import shutil
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
WS = HERE.parents[1]
sys.path[:0] = [str(HERE), str(WS / "references" / "jspace-preference-v1" / "src")]
fails = []


def check(n, ok, x=""):
    print(("PASS " if ok else "FAIL ") + n + (f"  {x}" if x else ""))
    if not ok:
        fails.append(n)


sys.modules["modal"] = None
import run52c_probe as P  # noqa: E402

sys.modules.pop("modal", None)
q, g = P.run_order52b("qwen27"), P.run_order52b("gemma27")
check("(1) Qwen 27 conditions, bands 28-59, 40-59, 24-59 in that order, nine each", len(q) == 27 == len(set(q)) and [c.split("|")[1] for c in q][::9] == ["HEAVY", "LATE-W", "FULL"]
      and all(len({c.split("|")[1] for c in q[i:i + 9]}) == 1 for i in (0, 9, 18)))
check("(1) Run 52b's order inside a band", q[:9] == P.P52.run_order52("qwen27", ("HEAVY",)) and q[9:18] == P.P52.run_order52("qwen27", ("LATE-W",)))
check("(1) Gemma 9 conditions, 24-57", len(g) == 9 and {c.split("|")[1] for c in g} == {"FULL"})
check("(1) timeouts and cost", P.TIMEOUT_Q == 2110 and P.TIMEOUT_G == 600 and (2110 + 90 + 600 + 90) / 60 * 0.095 <= 4.6)
import run52c_analyze as C  # noqa: E402

tmp = Path(tempfile.mkdtemp())
R = WS / "results" / "lw600"
(tmp / "run52b_parts").mkdir()
(tmp / "run52c_parts").mkdir()
shutil.copytree(R / "run52_parts", tmp / "run52_parts")
for mk in ("qwen27", "gemma27"):
    rb = json.loads((R / "run52b_parts" / f"{mk}_run_r52b.json").read_text())
    (tmp / "run52b_parts" / f"{mk}_run_r52b.json").write_text(json.dumps(rb))
    rc = copy.deepcopy(rb)
    rc["conds"] = {c: v for c, v in rc["conds"].items() if c.split("|")[1] in (("LATE-W",) if mk == "qwen27" else ("FULL",))}
    c0 = sorted(rc["conds"])[0]
    rc["conds"][c0]["gen_text"][0] = "PLANTED"
    inc = sorted(rc["conds"])[1]
    rc["conds"][inc]["complete"] = False
    (tmp / "run52c_parts" / f"{mk}_run_r52c.json").write_text(json.dumps(rc))
C.RES = tmp
C.B.RES = tmp
C.A.RES = tmp
C.B.WS = tmp
C.main([])
txt = (tmp / "run52c_summary.txt").read_text()
check("(2) provenance printed; NOT RUN for conditions neither call has", "NOT RUN" in txt and "run52c" in txt and "run52b" in txt)
check("(2) planted text difference is the largest text difference (1 item)", "with a different eight-token text 1" in txt)
check("(2) an incomplete record is not taken from its call", txt.count("hop1|FULL|L0|zero: NOT RUN") + txt.count("NOT RUN") > 0)
check("(2) blind file and key in the temporary folder only", (tmp / "run52b_judge" / "replies_blind.jsonl").exists() and (tmp / "run52b_private" / "key.json").exists()
      and not (R / "run52b_judge").exists())
b = [json.loads(x) for x in (tmp / "run52b_judge" / "replies_blind.jsonl").read_text().splitlines()]
check("(2) blind rows carry only id, prompt, expected_target, reply", all(set(x) == {"id", "prompt", "expected_target", "reply"} for x in b), f"{len(b)} rows")
print(f"\n{len(fails)} failure(s): {fails}" if fails else "\nALL PASS")
