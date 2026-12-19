"""Run 55 CPU test (no GPU, no Modal call). /usr/bin/python3 experiments/lw600/run55_cputest.py
Covers: the data file (77 items, Run 45's skip list, the mask descriptions, the wrong letters drawn with seed 55); every user text rebuilt by
Run 45's / Run 43's builders and, wrapped in the chat template as Run 45's stored rows show it, character for character equal to Run 45's
stored prompts (PROP D and N, LETYN right letter, LET, NAME-E), and the same render through the probe's own path (user_rows); the import of
run49_probe / run44 and install() (arms are Run 49's specs, stage-2 arms are config entries, sets, streams, stop codes); the analysis on
synthetic results (units, pairs, AUC and kept, U with the 2-nat rule and boundary items, the labels of Reading 1 in constructed cases, the
mask note, Reading 1b / 2 / 4 / 5, the mechanical checks failing when they should, Reading 3 with a synthetic stage 2); the launcher's
arithmetic and refusals."""
import copy
import json
import random
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
WS = HERE.parents[1]
sys.path.insert(0, str(HERE))
_real = sys.modules.get("modal")
sys.modules["modal"] = None
import run55_probe as PR  # noqa: E402
import run55_launch as LA  # noqa: E402

if _real is not None:
    sys.modules["modal"] = _real
else:
    sys.modules.pop("modal", None)
import run55_analyze as AN  # noqa: E402

FAILS = []


def check(cond, msg):
    print(("ok   " if cond else "FAIL ") + msg)
    if not cond:
        FAILS.append(msg)


# ------------------------------------------------------------------------------------------------ data file
D = json.loads((HERE / "data" / "run55_units_v1.json").read_text())
items = json.loads((HERE / "data" / "run24_items_v1.json").read_text())["items"]
by_id = {it["id"]: it for it in items}
R45 = json.loads((WS / "results" / "lw600" / "run45_parts" / "qwen27_run.json").read_text())
check(D["n_items"] == 77 and [x["id"] for x in D["items"]] == [it["id"] for it in items], "data file: the 77 items in file order")
check({x["id"]: x["skips"] for x in D["items"]} == R45["skips"], "data file: skip list equals Run 45's")
check(D["n_prop_pairs"] == sum(len(x["props"]) for x in D["items"]) == 596, f"data file: {D['n_prop_pairs']} item-property pairs")
P45, P43 = PR.imp45()
check(PR.rebuild_users(D, by_id, P45, P43) == [], "every user text rebuilt by Run 45's / Run 43's builders")
import run55_make_data as MK  # noqa: E402

WL = MK.wrong_letters(items)
check(all(WL[x["id"]] == x["wrong_letter"] for x in D["items"]), "wrong letters: random.Random(55) reproduces the file")
check(all(x["wrong_letter"] != x["letter"] and x["wrong_letter"] not in {str(w).strip()[:1].upper() for w in [by_id[x["id"]]["bridge"]] + by_id[x["id"]]["bridge_accept"]}
          for x in D["items"]), "wrong letter never a first letter of the name or its accepted forms")
check(all("[something]" in x["mask_desc"] or "[someone]" in x["mask_desc"] for x in D["items"]), "every mask description has a placeholder")
kinds = {"country": "country", "city": "city", "person": None, "element": None}
check(all(x["mask_desc"].split()[0] == "the" for x in D["items"]), "mask descriptions keep the article and the kind of entity")
check(all(by_id[x["id"]]["desc"].split()[1] == x["mask_desc"].split()[1] or x["mask_desc"].split()[1] == "[something]" for x in D["items"]),
      "mask descriptions keep the head word of the description (or replace an identifying modifier)")
leak = [x["id"] for x in D["items"] if by_id[x["id"]]["bridge"].lower() in x["mask_desc"].lower()]
check(not leak, f"no mask description contains the name {leak}")
m0 = D["items"][0]["props"][0]["M_user"]
check(m0 == "Is this true? The country where [something] is located is an island country.\nAnswer yes or no.", f"the prereg's example {m0!r}")

# ------------------------------------------------------------------------------------------------ render vs Run 45's stored prompts
rows45 = {(v["item"], v["name"], v["ptype"]): v["text"] for v in R45["rows45"].values()}
t0 = rows45[("pf_country_france", "C0", "D")]
u0 = D["items"][0]["props"][0]["D_user"]
pre, suf = t0[: t0.index(u0)], t0[t0.index(u0) + len(u0):]
check(pre == "<|im_start|>user\n" and suf.startswith("<|im_end|>\n<|im_start|>assistant\n"), "chat wrapper read from Run 45's rows")


class MockLM:
    def chat(self, u):
        return pre + u + suf


UR = PR.user_rows(D)
same = diff = miss = 0
keyf = {"r55_propD": lambda r: (f"C{r['j']}", "D"), "r55_propN": lambda r: (f"C{r['j']}", "N"),
        "r55_letyn": lambda r: ("LY0", "D") if r["which"] == "right" else None, "r55_let": lambda r: ("let", "D"), "r55_name": lambda r: ("br", "D")}
for sn, f in keyf.items():
    for r, u in UR[sn]:
        k = f(r)
        if k is None:
            continue
        t = rows45.get((r["id"],) + k)
        if t is None:
            miss += 1
        elif t == MockLM().chat(u):
            same += 1
        else:
            diff += 1
check(diff == 0 and same == 1421 and miss == 2, f"probe path prompts equal Run 45's stored prompts char for char: same {same}, differ {diff}, "
      f"no Run 45 row {miss} (LETYN where B and B' share a letter)")
check({k: len(v) for k, v in UR.items()} == {"r55_name": 77, "r55_propD": 596, "r55_propN": 596, "r55_mask": 596, "r55_letyn": 154, "r55_let": 77},
      "set sizes")
check({k: len(v) for k, v in PR.user_rows(D, set(PR.SMOKE_IDS)).items()}["r55_name"] == 10, "smoke: 10 items")

# ------------------------------------------------------------------------------------------------ install, arms as config entries
keys = PR.install(PR.STAGE1_ARMS, 0.358)
P49 = PR.imp49()
P44 = P49.P44
sp = {P44.SPEC[k]["label"]: P44.SPEC[k] for k in keys}
r49 = P49.arm_specs(0.358)
check(all(sp[l]["name"] == r49[l]["name"] and sp[l]["mode"] == r49[l]["mode"] and sp[l]["band"] == r49[l]["band"] and sp[l]["k"] == r49[l]["k"]
          and sp[l]["mu"] == r49[l]["mu"] and sp[l].get("alpha") == r49[l].get("alpha") for l in sp), "stage-1 arms are Run 49's specs")
check(sp["HEAVY"]["name"] == AN.HEAVY_NAME and "a_name" in sp["HEAVY"]["sets"] and "a_name" not in sp["LATE"]["sets"], "HEAVY carries the anchor")
check("r55_mask" in sp["INTACT"]["sets"] and all("r55_mask" not in sp[l]["sets"] for l in sp if l != "INTACT"), "mask set on INTACT only")
check(P44.ORDER_B == keys and P44.B_SETS[0] == "a_name" and all(s in P44.STREAMS for s in PR.SETS55), "order, sets, streams installed")
check(P44.BANDS["24-39"] == list(range(24, 40)) and P44.BANDS["48-59"] == list(range(48, 60)) and P44.BANDS["28-59"] == list(range(28, 60)), "bands")
check(P44.state_done("x", PR.LETSTOP) and not P44.state_done(" 1", PR.LETSTOP), "letter stop: first letter")
check(P44.state_done("Paris.", PR.NAMESTOP) and not P44.state_done("Paris", PR.NAMESTOP), "naming stop: R20.state_done(text, 1)")
check(all(P44.state_done(t, n) == P44.state_done._orig(t, n) for t in ("Paris", "Paris.", "the city of", "It is Paris and") for n in (1, 2, P49.NOSTOP)),
      "other rows: Run 44's state_done unchanged")
s2 = [PR.arm_spec({"label": "RAND-NOISE", "mode": "mms", "band": "28-59", "alpha": 0.358 * 8}, P49, P44),
      PR.arm_spec({"label": "RAND-BASIS", "mode": "dis", "band": "28-59", "kd": 32}, P49, P44)]
check(s2[0]["mode"] == "mms" and abs(s2[0]["alpha"] - 2.864) < 1e-9 and s2[1]["kd"] == 32 and s2[1]["name"] == "RAND-BASIS" and s2[1]["mu"] == "chat",
      "stage-2 arms are config entries (mms with a multiplied alpha; dis with k_d)")
try:
    PR.install([{"label": "A", "run49": "HEAVY"}, {"label": "A", "run49": "LATE"}])
    check(False, "repeated labels refused")
except RuntimeError:
    check(True, "repeated labels refused")


# ------------------------------------------------------------------------------------------------ analysis on synthetic results
def synth(seed=0, heavy_mode="hold", n_unnamed=30, drop=3.0, mask_mode="flat", let_mode="right", anchor_ok=True, r45_ok=True):
    rng = random.Random(seed)
    c1 = copy.deepcopy(R45["clean1"])
    if not r45_ok:
        it0 = next(iter(c1))
        j0 = next(iter(c1[it0]["props"]))
        c1[it0]["props"][j0]["D"][0] += 0.2
    anom, codes = {}, {"name": {}, "let": {}}
    names = {"INTACT": "clean", "HEAVY": AN.HEAVY_NAME, "HEAVY-ZERO": "jz|28-59|k10|zero"}
    unn = [x["id"] for x in D["items"]][:n_unnamed]
    for sn in PR.SETS55:
        rows = [dict(r, user=u) for r, u in UR[sn]]
        conds = {}
        for lab, nm in names.items():
            if sn == "r55_mask" and lab != "INTACT":
                continue
            c = {}
            for i, r in enumerate(rows):
                iid = r["id"]
                if sn in ("r55_propD", "r55_propN", "r55_mask", "r55_letyn"):
                    if sn == "r55_letyn":
                        z0 = c1[iid]["LY"][0][0] if r["which"] == "right" and c1[iid].get("LY") and c1[iid]["LY"][0] else (3.0 if r["which"] == "right" else -3.0)
                    else:
                        z0 = c1[iid]["props"][str(r["j"])]["D" if sn != "r55_propN" else "N"][0]
                    if sn == "r55_mask":
                        z = 0.0 if mask_mode == "flat" else z0
                    elif lab == "INTACT":
                        z = z0 + 0.01
                    elif iid in unn and lab == "HEAVY" and heavy_mode == "fall":
                        z = rng.gauss(0, 3)
                    elif iid in unn and lab == "HEAVY-ZERO":
                        z = rng.gauss(0, 3)
                    else:
                        z = z0 - 0.5
                    c[str(i)] = {"lodds": z, "lp_gold": -0.1, "lp_foil": -3.0}
                elif sn == "r55_name":
                    named = lab == "INTACT" or iid not in unn
                    c[str(i)] = {"lp_gold": -0.05 if named else -0.05 - drop, "text_raw": "x", "text": "x"}
                    codes["name"].setdefault(nm, {})[str(i)] = "B" if named else "other"
                else:
                    L = r["letter"] if (let_mode == "right" or lab == "INTACT") else "Q"
                    c[str(i)] = {"text_raw": L, "text": L, "lp_gold": -0.1}
                    codes["let"].setdefault(nm, {})[str(i)] = "B" if L == r["letter"] else "other"
            conds[nm] = c
        anom[sn] = {"rows": rows, "conds": conds}
    R49 = json.loads((WS / "results" / "lw600" / "run49_parts" / "qwen27_run_r49.json").read_text())
    an = copy.deepcopy(R49["anomia"]["a_name"]["conds"][AN.HEAVY_NAME])
    if not anchor_ok:
        k = next(iter(an))
        an[k]["correct"] = 1 - an[k]["correct"]
    anom["a_name"] = {"conds": {AN.HEAVY_NAME: an}}
    res = {"anomia": anom, "removed": {AN.HEAVY_NAME: {"r55_propD": 0.04}}, "errors": {}, "skipped": [],
           "r55": {"arms": [{"label": l, "name": n} for l, n in names.items()], "codes": codes, "r45clean": {"clean1": c1},
                   "render": {"same_as_run45_rows": 1421, "n_differ": 0, "no_run45_row": 2}}}
    return res, R49


res, R49 = synth()
L, S = AN.run(res, "run", R45, R49, D)
check(S["mechanical"]["ok"], f"mechanical checks pass on a faithful synthetic result ({S['mechanical']['M1']['n']} statements, anchor "
      f"{S['mechanical']['M2'].get('same')}/{S['mechanical']['M2'].get('n')})")
check(S["units"]["prop"] >= 60 and S["units"]["pairs"] >= 40, f"units {S['units']}")
h = S["reading1"]["HEAVY"]
check(h["label"] == AN.R1_HOLDS, f"HEAVY keeps the chain on U (uniform shift of z) -> {h['label']} (kept_U {h['kept_U']:.3f}, ci {h['ci']})")
check(S["reading1"]["HEAVY-ZERO"]["label"].startswith(AN.R1_FALLS) or S["reading1"]["HEAVY-ZERO"]["label"].startswith(AN.R1_INC),
      f"HEAVY-ZERO random on U -> {S['reading1']['HEAVY-ZERO']['label']} (kept_U {S['reading1']['HEAVY-ZERO']['kept_U']})")
check(S["arms_table"]["HEAVY"]["n_U"] == 30 and S["arms_table"]["HEAVY"]["n_boundary"] == 0, "U = 30 with the 2-nat rule")
check(not S["mask"]["note"] and abs(S["mask"]["auc"] - 0.5) < 1e-9, "flat mask: AUC 0.5, no note")
check(S["reading5"]["HEAVY"]["statement"] == AN.R5_YES, f"LET right on U above the permutation level -> {S['reading5']['HEAVY']['statement']}")
check(abs(S["reading2"]["HEAVY"]["diff"]) < 1e-9 and abs(S["reading1b"]["HEAVY"]["diff"]) < 1e-9, "Reading 1b / 2 zero when nothing differs")
r4 = S["reading4"]["HEAVY"]["D"]
check(r4["hits"] is not None and r4["c"] is not None, f"Reading 4 hits {r4['hits']:.3f} FA {r4['fa']:.3f} c {r4['c']:.2f}")

res, _ = synth(heavy_mode="fall", seed=3)
L, S = AN.run(res, "run", R45, R49, D)
check(S["reading1"]["HEAVY"]["label"] in (AN.R1_FALLS, AN.R1_INC), f"HEAVY random on U -> {S['reading1']['HEAVY']['label']}")
res, _ = synth(drop=1.0)
L, S = AN.run(res, "run", R45, R49, D)
check(S["arms_table"]["HEAVY"]["n_U"] == 0 and S["arms_table"]["HEAVY"]["n_boundary"] == 30 and S["reading1"]["HEAVY"]["label"] == AN.R1_NE,
      "drop of 1 nat: boundary items, NOT ENOUGH UNNAMED ITEMS")
check(any("fallback (HEAVY" in x for x in L), "fallback relation printed when U is too small")
res, _ = synth(n_unnamed=12)
L, S = AN.run(res, "run", R45, R49, D)
check(S["reading1"]["HEAVY"]["label"] == AN.R1_NE, "U of 12 items -> NOT ENOUGH UNNAMED ITEMS")
res, _ = synth(mask_mode="copy")
L, S = AN.run(res, "run", R45, R49, D)
check(S["mask"]["note"] and AN.MASK_NOTE in S["reading1"]["HEAVY"]["label"], f"mask AUC {S['mask']['auc']:.3f} >= 0.65 -> the note on every label")
res, _ = synth(let_mode="wrong")
L, S = AN.run(res, "run", R45, R49, D)
check(S["reading5"]["HEAVY"]["statement"] == AN.R5_NO, "LET wrong on U -> says nothing about form")
res, _ = synth(anchor_ok=False)
L, S = AN.run(res, "run", R45, R49, D)
check(not S["mechanical"]["M2"]["ok"] and not S["mechanical"]["ok"], "anchor differing on one item -> mechanical failure")
res, _ = synth(r45_ok=False)
L, S = AN.run(res, "run", R45, R49, D)
check(not S["mechanical"]["M1"]["ok"] and S["mechanical"]["M1"]["fail"] == 1, "one statement 0.2 away from Run 45 -> mechanical failure")
# stage 2
res, _ = synth()
res2, _ = synth(seed=7)
res2["r55"]["arms"] = [{"label": "RAND-NOISE", "name": AN.HEAVY_NAME, "spec": {"mode": "mms"}}, {"label": "RAND-BASIS", "name": "jz|28-59|k10|zero",
                                                                                                    "spec": {"mode": "dis"}}]
L, S = AN.run(res, "run", R45, R49, D, res2)
r3 = S["reading3"]
check(r3["RAND-NOISE"]["own"]["label"] == AN.R3_NOT, f"stage 2 same as HEAVY -> {r3['RAND-NOISE']['own']['label']}")
check(r3["RAND-BASIS"]["own"]["label"].startswith(AN.R3_SPEC) or r3["RAND-BASIS"]["own"]["label"] == AN.R3_UNC,
      f"stage 2 random on U -> {r3['RAND-BASIS']['own']['label']} (diff {r3['RAND-BASIS']['own'].get('diff')})")

# ------------------------------------------------------------------------------------------------ launcher
tot, sc, src = LA.whole_run()
check(abs(LA.worst_usd("smoke") - (480 + 90) / 60 * 0.095) < 1e-9, f"smoke worst ${LA.worst_usd('smoke'):.4f}")
check(any("whole run" in x for x in LA.arithmetic()), f"arithmetic lines; whole run ${tot:.4f} (smoke {src})")
with tempfile.TemporaryDirectory() as td:
    LA.CALLS = Path(td) / "calls.txt"
    LA.RES = Path(td)
    LA.CALLS.write_text("spawned fc-1 qwen27/smk_r55 app=lw600-r55\n")
    check(LA.dup_reason("qwen27/smk_r55") is not None, "a second smoke call is refused")
    check(LA.dup_reason("qwen27/run_r55") is None, "production allowed once")
    LA.CALLS.write_text("spawned fc-1 qwen27/smk_r55 app=lw600-r55\nspawned fc-2 qwen27/run_r55 app=lw600-r55\n")
    check(LA.dup_reason("qwen27/run_r55") is not None and LA.dup_reason("qwen27/run2_r55") is None, "stage 1 once; stage 2 separate")
    check(LA.stage_of("qwen27/run2_r55") == "run2" and LA.stage_of("qwen27/run_r55") == "run", "stage names")

print(f"\n{len(FAILS)} failure(s)" + (": " + "; ".join(FAILS) if FAILS else ""))
sys.exit(1 if FAILS else 0)
