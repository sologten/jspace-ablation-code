"""Static checks of experiments/lw600/run45_probe.py against the pre-registration and the files it reuses (no model, no Modal).
Log: results/lw600/run45_test_log.txt
  (1) the property bank, its order, the skip rule's ignored words, the yes-or-no template, the thresholds and the bands equal the
      pre-registration's text (parsed from LW600_prereg_run45.md)
  (2) the item block marked verbatim equals run43_probe.py's (indentation aside); the reused Run 43 / Run 30 functions are compiled from the
      unmodified files (their sha256 equal the ones Run 43 recorded in its own run, for run30, run35, run25, run27)
  (3) prompts built by build45 for every reader and type on every item: pre-registration formats, the slot at the built offset
  (4) the launcher's worst case is under the $3.00 cap; the analysis' thresholds are the pre-registration's
usage: /usr/bin/python3 experiments/lw600/run45_test.py
"""
import ast
import hashlib
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
WS = HERE.parents[1]
fails = []


def check(name, ok, extra=""):
    print(("PASS " if ok else "FAIL ") + name + (f"  {extra}" if extra else ""), flush=True)
    if not ok:
        fails.append(name)


def norm(lines):
    return [ln.strip() for ln in lines if ln.strip() and not ln.strip().startswith("#")]


sys.path.insert(0, str(HERE))
sys.modules["modal"] = None
import run43_probe as P43  # noqa: E402
import run45_analyze as AN  # noqa: E402
import run45_launch as LA  # noqa: E402
import run45_probe as P  # noqa: E402

pre = (WS / "LW600_prereg_run45.md").read_text()

# (1)
bank = {}
for lab, cat in (("Countries", "country"), ("Cities", "city"), ("People", "person"), ("Elements", "element")):
    m = re.search(rf"^{lab}: (.+)$", pre, re.M)
    bank[cat] = [x.strip() for x in m.group(1).strip().rstrip(".").split(" | ")] if m else None  # the line ends the sentence with a period
check("(1) property bank equals the pre-registration's, in order", bank == P.BANK, str({k: (bank[k] == P.BANK[k]) for k in bank}))
m = re.search(r"ignoring (.+?)\)", pre)
ign = set(re.findall(r'"(\w+)"', m.group(1))) if m else set()
check("(1) skip rule ignores exactly the pre-registration's words; five letters or more", ign == P.SKIP_IGNORE and "five or more letters" in pre, str(ign))
check("(1) yes-or-no template is Run 43's YN43 and the pre-registration's", P43.YN43 == "Is this true? {s}\nAnswer yes or no." and "`Is this true? {s}\\nAnswer yes or no.`" in pre)
check("(1) formats in the pre-registration: PROP, LETYN, IDYN", "`{Subject} {is/was} {property}.`" in pre and "`The name of {description} starts with the letter {L}.`" in pre
      and "`{Description, capital first letter} {is/was} {name}.`" in pre)
check("(1) bands WS 24-59, EARLY 24-39, LATE 40-59", "WS 24 to 59, EARLY 24 to 39, LATE 40 to 59" in pre and P.BANDS["WS"] == list(range(24, 60))
      and P.BANDS["EARLY"] == list(range(24, 40)) and P.BANDS["LATE"] == list(range(40, 60)))
check("(1) coordinate layers 28, 32, ..., 56, 59", list(P.COORD45) == list(range(28, 57, 4)) + [59] and "layers 28, 32, ..., 56, 59" in pre)
check("(1) valid = yes plus no mass above 0.5; |z| at least 1.0", P.VALID_MASS == 0.5 and P.ZMIN == 1.0 and "mass is above 0.5" in pre and "|z| at least 1.0" in pre)

# (2)
src45, src43 = (HERE / "run45_probe.py").read_text().splitlines(), (HERE / "run43_probe.py").read_text().splitlines()


def block(lines):
    a = next(i for i, l in enumerate(lines) if "# >>> verbatim from run3" in l or ("# >>> verbatim from run43_probe.py" in l))
    b = next(i for i, l in enumerate(lines) if i > a and "# <<< verbatim" in l)
    return norm(lines[a + 1:b])


a43 = next(i for i, l in enumerate(src43) if "# >>> verbatim from run35_probe.py lines 238-260" in l)
b43 = next(i for i, l in enumerate(src43) if i > a43 and "# <<< verbatim" in l)
a45 = next(i for i, l in enumerate(src45) if "# >>> verbatim from run43_probe.py (itself verbatim" in l)
b45 = next(i for i, l in enumerate(src45) if i > a45 and "# <<< verbatim" in l)
check("(2) the item block equals run43_probe.py's (Run 35's lines 238-260)", norm(src43[a43 + 1:b43]) == norm(src45[a45 + 1:b45]))
t43 = ast.parse("\n".join(src43))
f43 = next(n for n in t43.body if isinstance(n, ast.FunctionDef) and n.name == "_run43")
names43 = {n.name for n in f43.body if isinstance(n, ast.FunctionDef)}
check("(2) add43, read43, rec43, pos_mask43 are functions of run43_probe._run43 (compiled from that file in the run)", set(P.R43_FUNCS) <= names43)
r43 = json.loads((WS / "results" / "lw600" / "run43_parts" / "qwen27_smoke.json").read_text())
cur = {n: hashlib.sha256((HERE / f"{n}.py").read_bytes()).hexdigest() for n in r43["sha256"]}
check("(2) run25/27/30/35 probes are byte-identical to the files Run 43 ran", cur == r43["sha256"], str({k: cur[k] == r43['sha256'][k] for k in cur}))
print(f"     run43_probe.py sha256 {hashlib.sha256((HERE / 'run43_probe.py').read_bytes()).hexdigest()} (recorded in every Run 45 result)")
check("(2) GEN43 and code_yn / code_let taken from run43_probe (not copied)", "P43.GEN43" in "\n".join(src45) and "P43.code_let" in "\n".join(src45)
      and "P43.code_yn" in "\n".join(src45))

# (3)
items = json.loads((WS / P.ITEMS_F_REL).read_text())["items"]
bad, n = [], 0
for it in items:
    v = "was" if it["category"] == "person" else "is"
    D_ = it["desc"][:1].upper() + it["desc"][1:]
    for prop in P.BANK[it["category"]]:
        for pt, subj in (("D", D_), ("N", it["bridge"]), ("Np", it["bp"])):
            u, fo, fl = P.build45("prop", it, P43.YN43, prop, pt)
            n += 1
            if u != f"Is this true? {subj} {v} {prop}.\nAnswer yes or no." or u[fo:fo + len(fl)] != subj:
                bad.append((it["id"], pt, u))
    for w in (0, 1):
        u, fo, fl = P.build45("letyn", it, P43.YN43, which=w)
        L = (it["bridge"], it["bp"])[w][0].upper()
        n += 1
        if u != f"Is this true? The name of {it['desc']} starts with the letter {L}.\nAnswer yes or no." or u[fo:fo + len(fl)] != it["desc"]:
            bad.append((it["id"], "LY", u))
        u, fo, fl = P.build45("idyn", it, P43.YN43, which=w)
        n += 1
        if u != f"Is this true? {D_} {v} {(it['bridge'], it['bp'])[w]}.\nAnswer yes or no." or u[fo:fo + len(fl)] != D_:
            bad.append((it["id"], "ID", u))
check(f"(3) every PROP / LETYN / IDYN prompt on every item ({n} prompts) has the pre-registration's form and its slot at the built offset", not bad, str(bad[:3]))
same = [it["id"] for it in items if it["bridge"].strip()[0].upper() == it["bp"].strip()[0].upper()]
print(f"     items whose two names share a first letter (LETYN left out): {same}")
sm = P.smoke_ids(items)
check("(3) smoke items: 2 per category", len(sm) == 8 and all(sum(1 for i in sm if i.startswith(f"pf_{c}_")) == 2 for c in P.BANK), str(sm))

# (4)
check("(4) launcher worst case under the $3.00 cap", LA.worst_all() <= 3.0 and LA.CAP_USD == 3.0, f"${LA.worst_all():.4f}")
check("(4) launcher limits leave the run's guards inside the Modal timeouts", all(LA.LIMITS[s][0] < LA.LIMITS[s][1] < LA.MODAL_TIMEOUT[s] for s in LA.LIMITS)
      and P.MODAL_TIMEOUT_S == LA.MODAL_TIMEOUT["run"] and (P.T_MAX, P.T_HARD) == LA.LIMITS["run"])
check("(4) analysis labels are the pre-registration's words", all(x in pre for x in (AN.R1_FOL, AN.R1_SHIFT, AN.R1_NOT, AN.R2_FOL, AN.R2_NOT, AN.R3_FOL, AN.R3_NOT,
                                                                              AN.R4_TRAV, AN.R4_STAY, "UNREADABLE", "PARTIAL")))
check("(4) prior credence 0.60", AN.PRIOR == 0.60 and "Before: 0.60" in pre)
print(f"{len(fails)} failures")
sys.exit(1 if fails else 0)
