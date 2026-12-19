"""Static checks of experiments/lw600/run43_probe.py against the files it copies from (no model, no Modal). Log: results/lw600/run43_test_log.txt
  (1) R36_IDS equals run36_probe.HELD_OUT (parsed, not imported); SMOKE_IDS are one Run 35 item and one Run 36 item.
  (2) code_let and code_yn are run38b_probe.py's, line for line.
  (3) the item block marked verbatim equals run35_probe.py lines 238-260 (indentation aside); the anchor row block equals run35_probe.py 262-273.
  (4) cands35's body equals run35_probe.py cands_of (294-314) but for its name; whole_forms equals run37_probe.py's.
  (5) the PX operator is compiled from the unmodified run30_probe.py (nested_closures on _run30's clean_coords, px_fn, logged, r30_record).
  (6) the launcher's worst case is under the $5.00 cap.
"""
import ast
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
fails = []


def check(name, ok, extra=""):
    print(("PASS " if ok else "FAIL ") + name + (f"  {extra}" if extra else ""), flush=True)
    if not ok:
        fails.append(name)


def norm(lines):
    return [ln.strip() for ln in lines if ln.strip() and not ln.strip().startswith("#")]


def fn_src(path, name, outer=None):
    t = ast.parse(Path(path).read_text())
    body = t.body
    if outer:
        body = next(n for n in t.body if isinstance(n, ast.FunctionDef) and n.name == outer).body
    f = next(n for n in body if isinstance(n, ast.FunctionDef) and n.name == name)
    lines = Path(path).read_text().splitlines()[f.lineno - 1:f.end_lineno]
    return lines


P43 = HERE / "run43_probe.py"
s43 = P43.read_text()
t36 = ast.parse((HERE / "run36_probe.py").read_text())
held = next(ast.literal_eval(n.value) for n in t36.body if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "HELD_OUT")
t43 = ast.parse(s43)
r36 = next(ast.literal_eval(n.value) for n in t43.body if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "R36_IDS")
smoke = next(ast.literal_eval(n.value) for n in t43.body if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "SMOKE_IDS")
t25 = ast.parse((HERE / "run25_probe.py").read_text())
e_ids = next(ast.literal_eval(n.value) for n in t25.body if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "E_IDS")
check("(1) R36_IDS == run36_probe.HELD_OUT", r36 == held, f"{len(r36)} / {len(held)}")
check("(1) SMOKE_IDS: one Run 35 item, one Run 36 item", smoke[0] in e_ids and smoke[1] in held, str(smoke))
for nm in ("code_let", "code_yn"):
    check(f"(2) {nm} equals run38b_probe.py's", fn_src(P43, nm) == fn_src(HERE / "run38b_probe.py", nm))
L35 = (HERE / "run35_probe.py").read_text().splitlines()
L43 = s43.splitlines()
i = next(k for k, ln in enumerate(L43) if "verbatim from run35_probe.py lines 238-260" in ln)
blk = L43[i + 1: i + 1 + 23]
check("(3) item block equals run35_probe.py 238-260", norm(blk) == norm(L35[237:260]), str([a for a, b in zip(norm(blk), norm(L35[237:260])) if a != b][:2]))
i = next(k for k, ln in enumerate(L43) if "verbatim from run35_probe.py lines 262-273" in ln)
blk = L43[i + 1: i + 1 + 12]
check("(3) anchor row block equals run35_probe.py 262-273", norm(blk) == norm(L35[261:273]), str([a for a, b in zip(norm(blk), norm(L35[261:273])) if a != b][:2]))
a_ = norm(fn_src(P43, "cands35", "_run43")[2:])
b_ = norm(fn_src(HERE / "run35_probe.py", "cands_of", "_run35")[2:])
b_ = [x.replace("P25.desc_span", "P25.desc_span").replace("cand_chars(", "P35.cand_chars(") if "cand_chars(" in x and "P35." not in x else x for x in b_]
check("(4) cands35 equals run35_probe cands_of (P35.cand_chars qualified)", a_ == b_, str([(x, y) for x, y in zip(a_, b_) if x != y][:2]))
check("(4) whole_forms equals run37_probe.py's", norm(fn_src(P43, "whole_forms", "_run43")[2:]) == norm(fn_src(HERE / "run37_probe.py", "whole_forms", "_run37")[2:]))
check("(5) PX compiled from run30_probe.py's _run30 (clean_coords, px_fn, logged, r30_record)",
      'R30_FUNCS = ("clean_coords", "px_fn", "logged", "r30_record")' in s43 and 'P35.nested_closures(P30.__file__, "_run30", R30_FUNCS, ns30)' in s43)
sys.path.insert(0, str(HERE))
import run43_launch as LA  # noqa: E402
check("(6) launcher worst case under the cap", LA.worst_all() <= 5.0 + 1e-9, f"${LA.worst_all():.3f} (smoke {LA.worst_usd('smoke'):.3f}, run {LA.worst_usd('run'):.3f})")
print(f"{len(fails)} failures")
sys.exit(1 if fails else 0)
