"""Checks for experiments/lw600/run16_mhanomia.py that need no GPU: arms, bands, labels, scoring helpers, the items file, and that Run 2,
4, 5 and 9c are only imported (never assigned) and every attribute used exists.  /usr/bin/python3 experiments/lw600/run16_test.py"""
import ast
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run16_mhanomia as R16  # noqa: E402

fails = []


def check(name, ok, extra=""):
    print(("PASS " if ok else "FAIL ") + name + (f"  {extra}" if extra else ""))
    if not ok:
        fails.append(name)


B = R16.BANDS
check("bands", B["29-59"] == list(range(29, 60)) and B["29-39"] == list(range(29, 40)) and B["40-49"] == list(range(40, 50))
      and B["50-59"] == list(range(50, 60)) and B["29-49"] == list(range(29, 50)) and B["20-28"] == list(range(20, 29)))
check("layers cover every band", all(l in R16.LAYERS for v in B.values() for l in v))
names = [a["name"] for a in R16.ARMS]
check("16 arms, unique", len(names) == 16 == len(set(names)), str(names))
check("labels", all(n in R16.LABEL16 for n in names))
check("every mms band has a jin arm", all(f"jin|{a['band']}" in names for a in R16.ARMS if a["mode"] == "mms"))
check("J_full runs before transfer", names.index("jin|29-59") < names.index("xfer|29-59"))
check("tau is Run 9a's, M 256", R16.TAU9A == 0.4337577149271965 and R16.M_RS == 256)
# scoring helpers
S = R16.score_answer
check("exact plain", S(" Paris.", "Paris", ["paris"], "twohop") == {"exact": 1, "lenient": 1})
check("exact after article", S(" the Seine", "Seine", ["seine"], "river")["exact"] == 1)
check("lenient only", S(" It is Paris", "Paris", ["paris"], "twohop") == {"exact": 0, "lenient": 1})
check("wrong", S(" Lyon", "Paris", ["paris"], "twohop") == {"exact": 0, "lenient": 0})
check("multiword display", S(" William Shakespeare", "William", ["william", "william shakespeare"], "singlehop")["exact"] == 1)
check("number word", S(" eight legs", "8", ["8", "eight"], "twohop")["lenient"] == 1)
check("arith exact", S(" 15\n", "15", ["15"], "arith") == {"exact": 1, "lenient": 1})
check("arith wrong", S(" 51", "15", ["15"], "arith") == {"exact": 0, "lenient": 0})
O = R16.own_answer
check("own word", O(" Lyon.", "Paris", ["paris"], "twohop") == ("Lyon", "ok"))
check("own article", O(" the Rhine river", "Seine", ["seine"], "river")[0] == "Rhine river")
check("own fragment", O(" Par", "Paris", ["paris"], "twohop")[1] == "fragment of gold")
check("own number", O(" 21", "15", ["15"], "arith") == ("21", "ok"))
check("own non-English", O(" 巴黎", "Paris", ["paris"], "twohop")[0] is None)
check("own empty", O(" ...", "Paris", ["paris"], "twohop")[0] is None)
check("own function word", O(" the same", "Portuguese", ["portuguese"], "twohop")[0] is None and O(" not Jerusalem", "Tokyo", ["tokyo"], "singlehop")[0] is None)
check("gen_done 1", not R16.gen_done(" Paris", 1) and R16.gen_done(" Paris.", 1) and R16.gen_done(" Paris is", 1))
check("gen_done 2", not R16.gen_done(" Buenos Aires", 2) and R16.gen_done(" Buenos Aires,", 2))
check("gen_done newline", R16.gen_done(" 15\n", 1))
check("cue", R16.cue_of("Paris") == "Pa" and R16.cue_of("Nile") == "Ni" and R16.cue_of("war") == "w" and R16.cue_of("Au") is None
      and R16.cue_of("15") == "1" and R16.cue_of("8") is None)
check("completed word", R16.completed_word("Pa", "ris, the") == "paris" and R16.completed_word("Ma", "drid") == "madrid")
# modules
tree = ast.parse((HERE / "run16_mhanomia.py").read_text())


def names_of(path):
    t = ast.parse(Path(path).read_text())
    out = {n.name for n in ast.walk(t) if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
    out |= {x.id for n in ast.walk(t) if isinstance(n, ast.Assign) for x in n.targets if isinstance(x, ast.Name)}
    out |= {e.id for n in ast.walk(t) if isinstance(n, ast.Assign) for x in n.targets if isinstance(x, ast.Tuple) for e in x.elts if isinstance(e, ast.Name)}
    return out


for mod, fn in (("R2", "lesion_formats.py"), ("R4", "lesion_answers.py"), ("R5", "lesion_anomia.py"), ("R9C", "run9c_lesion.py")):
    used = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id == mod}
    assigned = [n for n in ast.walk(tree) if isinstance(n, (ast.Assign, ast.AugAssign)) and any(
        isinstance(t, ast.Attribute) and isinstance(t.value, ast.Name) and t.value.id == mod for t in (n.targets if isinstance(n, ast.Assign) else [n.target]))]
    check(f"{mod} never assigned", not assigned)
    missing = sorted(used - names_of(HERE / fn))
    check(f"{mod} attributes exist {missing}", not missing)
# items file
ip = HERE.parents[1] / R16.ITEMS_REL
if ip.exists():
    d = json.load(open(ip))
    it = d["items"]
    n = d["n"]
    check("item counts", n == {"twohop": 149, "analogy": 60, "river": 24, "arith": 40, "singlehop": 48}, str(n))
    check("ids unique", len({x["id"] for x in it}) == len(it))
    check("foils differ in the first character", all(x["foil"][0].lower() != x["answer"][0].lower() for x in it))
    check("bridges where needed", all(x.get("bridge") and x.get("bridge_desc") and x.get("bridge_foil") for x in it if x["task"] in ("twohop", "river")))
    check("bridge foil differs", all(x["bridge_foil"].lower() != x["bridge"].lower() for x in it if x.get("bridge")))
    check("prompts or chat", all((x.get("prompt") or x.get("chat")) for x in it))
    check("questions have a blank", all("___" in x["q"] for x in it) and all("___" in f["q"] for f in d["fictional"]))
    check("fictional about 60", 55 <= len(d["fictional"]) <= 70, str(len(d["fictional"])))
    check("arith questions keep the two-shot prefix", all(x["q"].startswith("Compute.\n(2 + 3) x 4 + 1 = 21") for x in it if x["task"] == "arith")
          and all(f["q"].startswith("Compute.\n") for f in d["fictional"] if f["task"] == "arith"))
    ar = [x for x in it if x["task"] == "arith"]
    check("arith answers", all(int(x["answer"]) == (x["operands"][0] + x["operands"][1]) * x["operands"][2] + x["operands"][3] and 10 <= int(x["answer"]) <= 99 for x in ar))
else:
    check("items file exists", False, str(ip))
print(f"{len(fails)} failures")
sys.exit(1 if fails else 0)
