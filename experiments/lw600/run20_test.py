"""Checks for experiments/lw600/run20_chatmu.py that need no GPU and no torch: bands, arms and container orders, constants, the scoring
helpers on hand-written outputs, that no answer of the two-step items is treated as filler, the item files, the launch defaults against the
$5 cap, and that Run 2, 4, 5, 9c and the shared LL operator are only imported (every attribute used exists, the operator is unchanged).
The end-to-end CPU run is experiments/lw600/run20_cputest.py (needs torch).  /usr/bin/python3 experiments/lw600/run20_test.py"""
import ast
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
WS = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.modules["modal"] = None
import run20_chatmu as R  # noqa: E402
import run20_launch as RL  # noqa: E402

sys.modules.pop("modal", None)
fails = []


def check(name, ok, extra=""):
    print(("PASS " if ok else "FAIL ") + name + (f"  {extra}" if extra else ""))
    if not ok:
        fails.append(name)


B = R.BANDS
check("bands", B["29-59"] == list(range(29, 60)) and B["29-49"] == list(range(29, 50)) and B["50-59"] == list(range(50, 60))
      and B["24-59"] == list(range(24, 60)) and B["24-49"] == list(range(24, 50)) and B["16-49"] == list(range(16, 50))
      and B["16-59"] == list(range(16, 60)) and B["16-28"] == list(range(16, 29)))
check("layers 16-59 (means at every band layer)", R.LAYERS == list(range(16, 60)))
check("B order", R.ORDER_B == ["clean", "jin|29-59|k10|chat", "jin|29-59|k10|raw", "ll|29-59|chat", "rs|29-59|k10|chat", "jin|29-49|k10|chat",
                                "jin|24-49|k10|chat", "jin|16-49|k10|chat", "jin|24-59|k10|chat", "jin|16-59|k10|chat", "jin|50-59|k10|chat",
                                "jin|16-28|k10|chat", "rs|24-59|k10|chat"], str(R.ORDER_B))
check("C order", R.ORDER_C == ["clean", "jin|29-59|k10|chat", "ll|29-59|chat", "dis|29-59|kd2|chat", "dis|29-59|kd4|chat", "dis|29-59|kd8|chat",
                                "jin|29-59|k10|raw", "jin|16-59|k10|chat", "jin|24-59|k10|chat", "mms|29-59|k10|raw"], str(R.ORDER_C))
check("every ordered arm has a spec with the right part", all("B" in R.SPEC[n]["parts"] for n in R.ORDER_B) and all("C" in R.SPEC[n]["parts"] for n in R.ORDER_C))
check("spec names unique and complete", sorted(R.SPEC) == sorted(set(R.ORDER_B) | set(R.ORDER_C)) and len(R.ARMS) == len(R.SPEC))
check("means: chat for all but the raw anchors", all(R.SPEC[n]["mu"] == ("raw" if n.endswith("|raw") else "chat") for n in R.SPEC if n != "clean"))
check("k 10 for J and rs arms, LL starts at 41, dis k_d 2/4/8", all(R.SPEC[n]["k"] == 10 for n in R.SPEC if R.SPEC[n]["mode"] in ("jin", "rs", "mms"))
      and R.SPEC["ll|29-59|chat"]["k"] == 41 and [R.SPEC[n]["kd"] for n in R.ORDER_C if n.startswith("dis")] == [2, 4, 8])
check("tau and M are Run 9a's", R.TAU9A == 0.4337577149271965 and R.M_RS == 256)
check("mms alpha is Run 16's 29-59 value", R.ALPHA_MMS == 0.3729179011316588)
p16 = WS / "results" / "lw600" / "run16_parts" / "qwen27_run.json"
if p16.exists():
    check("mms alpha equals Run 16's results file", json.load(open(p16))["alpha"]["29-59"] == R.ALPHA_MMS)
check("generation lengths", R.STATE_MAX == 32 and R.NAME_MAX == 6)
check("text skip of the two-step container", R.TEXT_SKIP_C == RL.TEXT_SKIP_C == ["jin|29-59|k10|chat", "jin|29-59|k10|raw", "ll|29-59|chat"])
check("cue template", R.CUE_Q.endswith(' (Hint: the answer begins with "{cue}")') and R.CUE_Q.startswith(R.STATE_Q))
check("Run 16's A/B templates", R.REC_Q == "{q} A) {x} B) {y}. Answer with A or B." and R.BR_Q == "Which is {desc}? A) {x} B) {y}. Answer with A or B.")
check("C readouts: state first, bridge naming last", R.C_SETS[:5] == ["th_state", "th_ab", "th_cue", "th_brab", "th_brname"])
# ---------------------------------------------------------------- scoring helpers
S = R.score_state
cases = [(" Paris.", "Paris", ["paris"], 1, 1), ("\n\nParis", "Paris", ["paris"], 1, 1), ("The answer is Paris.", "Paris", ["paris"], 0, 1),
         ("It is Paris", "Paris", ["paris"], 0, 1), ("Not Paris", "Paris", ["paris"], 0, 0), ("<think>\nhmm</think>\n\nParis.", "Paris", ["paris"], 1, 1),
         ("<think>\nthe capital is", "Paris", ["paris"], 0, 0), ("Lyon", "Paris", ["paris"], 0, 0), ("Atlantic Ocean", "Atlantic", ["atlantic", "atlantic ocean"], 1, 1),
         ("Eight", "8", ["8", "eight"], 0, 1), ("The letter O.", "O", ["o"], 0, 1), ("**Paris**", "Paris", ["paris"], 1, 1), ("Paris, not Lyon", "Paris", ["paris"], 1, 1),
         ("Unknown", "Paris", ["paris"], 0, 0), ("down", "down", ["down"], 1, 1)]
bad = [(t, S(t, a, acc)) for t, a, acc, ex, le in cases if (S(t, a, acc)["exact"], S(t, a, acc)["lenient"]) != (ex, le)]
check("score_state exact / lenient", not bad, str(bad))
check("anywhere is diagnostic", S("The capital of Japan is Tokyo.", "Tokyo", ["tokyo"])["anywhere"] == 1 and S("The capital of Japan is Tokyo.", "Tokyo", ["tokyo"])["lenient"] == 0)
F = R.fail_kind
check("fail kinds", F("", False) == "empty" and F("\n\n\n", False) == "newline" and F("<think>\nlet me think", False) == "think"
      and F("The answer is", False) == "filler" and F("Unknown.", False) == "filler" and F("Not Paris", False) == "negated"
      and F("巴黎", False) == "non_latin" and F("Lyon", False, zipf=3.1) == "wrong_word" and F("Lyon", False, vocab={"lyon"}) == "wrong_word"
      and F("Xqzt", False, zipf=0.0) == "fragment" and F("Paris", True) == "ok")
D_ = R.state_done
check("state_done", not D_("Paris") and D_("Paris.") and not D_("The answer is") and not D_("The answer is Paris") and D_("The answer is Paris,")
      and not D_("\n\n") and D_("\n\nParis\n") and not D_("<think>\nlet me") and D_("<think>\nx</think>\n\nParis ") and not D_("Buenos Aires", 2)
      and D_("Buenos Aires.", 2) and not D_("Lima,", 2) and D_("Lima, Peru.", 2) and D_("8."))
check("cue", R.cue_of("Paris") == "Pa" and R.cue_of("war") == "w" and R.cue_of("Au") is None and R.cue_of("15") == "1" and R.cue_of("8") is None)
# ---------------------------------------------------------------- items
d16 = json.load(open(WS / R.TH_REL))
keep = json.load(open(WS / R.TH_KEEP_REL))
byid = {x["id"]: x for x in d16["items"]}
th = [byid[i] for i in keep["ids"] if i in byid]
from collections import Counter  # noqa: E402

check("two-step kept items 105 / 39 / 48", len(th) == len(keep["ids"]) == 192 and Counter(x["task"] for x in th) == Counter({"twohop": 105, "analogy": 39, "singlehop": 48}))
check("two-step questions have a blank", all("___" in x["q"] for x in th))
check("bridges on every two-hop item", all(x.get("bridge") and x.get("bridge_desc") and x.get("bridge_foil") for x in th if x["task"] == "twohop"))
words_used = set()
for x in th:
    for key in ("answer", "answer_disp", "bridge", "bridge_disp"):
        if x.get(key):
            words_used.update(R.words(x[key])[:1])
    for key in ("accept", "bridge_accept"):
        for w in x.get(key, []) or []:
            words_used.update(R.words(w)[:1])
clash = sorted(w for w in words_used if w in R.STOP or w in R.NEGATORS or w in R.REFUSAL)
check("no answer or bridge first word is filler, a negator or a refusal", not clash, str(clash))
gold_ok = [S(x["answer"], x["answer"], x["accept"])["lenient"] for x in th] + [S(x["bridge"], x["bridge"], x.get("bridge_accept", []))["lenient"] for x in th if x.get("bridge")]
check("every gold and bridge scores as its own answer", all(gold_ok))
ki = json.load(open(HERE / "data" / "run15_keep_items.json"))["keep_items"]
check("Run 5's 153 kept naming items", len(ki) == 153)
# ---------------------------------------------------------------- launch defaults against the cap
mx = sum(th_ + 90 for _, th_ in (RL.DEFAULTS["B"], RL.DEFAULTS["C"])) / 60 * 0.095
check("two containers at their hard stops stay under $5 at $0.095 per container-minute", mx < 5.0, f"${mx:.2f}")
src = (HERE / "run20_chatmu.py").read_text()
check("app lw600-r20, wordfreq in the image, 34 min timeout", '"LW600_APP20", "lw600-r20"' in src and 'pip_install("wordfreq==3.1.1")' in src and "timeout=34 * 60" in src)
check("launch uses spawn and the 120 s watchdog", '.spawn(model, stage, json.dumps(cfg))' in (HERE / "run20_launch.py").read_text() and '"load_kill": 120' in (HERE / "run20_launch.py").read_text())
op = HERE / "run19_ll_operator.py"
check("shared LL operator unchanged (sha256 101863a1...)", hashlib.sha256(op.read_bytes()).hexdigest().startswith("101863a1"))
tree = ast.parse(src)


def names_of(path):
    t = ast.parse(Path(path).read_text())
    out = {n.name for n in ast.walk(t) if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
    out |= {x.id for n in ast.walk(t) if isinstance(n, ast.Assign) for x in n.targets if isinstance(x, ast.Name)}
    out |= {e.id for n in ast.walk(t) if isinstance(n, ast.Assign) for x in n.targets if isinstance(x, ast.Tuple) for e in x.elts if isinstance(e, ast.Name)}
    return out


for mod, fn in (("R2", "lesion_formats.py"), ("R4", "lesion_answers.py"), ("R5", "lesion_anomia.py"), ("R9C", "run9c_lesion.py"), ("LLOP", "run19_ll_operator.py")):
    used = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id == mod}
    assigned = [n for n in ast.walk(tree) if isinstance(n, (ast.Assign, ast.AugAssign)) and any(
        isinstance(t, ast.Attribute) and isinstance(t.value, ast.Name) and t.value.id == mod for t in (n.targets if isinstance(n, ast.Assign) else [n.target]))]
    check(f"{mod} never assigned", not assigned)
    missing = sorted(x for x in used - names_of(HERE / fn) if not x.startswith("__"))
    check(f"{mod} attributes exist", not missing, f"missing {missing}")
print(f"{len(fails)} failures")
sys.exit(1 if fails else 0)
