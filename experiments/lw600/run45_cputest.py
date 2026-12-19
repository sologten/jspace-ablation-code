"""CPU end-to-end test of experiments/lw600/run45_probe.py (Run 45). No GPU, no Modal, nothing is spawned. Tiny model with Qwen3.6-27B's
architecture and the real tokenizer (run20_cputest.build_tiny at /tmp/r20_tiny), a random fake J-lens (layers 0-62), the real item file.
The tiny model's yes / no mass is near zero, so for the unit path the test sets run45_probe.VALID_MASS and ZMIN to 0 (test only).
  (1) prompts of every reader and type equal the pre-registration's formats (rebuilt here independently), the slot tokens spell the slot,
      Run 43's anchor rows have Run 43's own texts (Run 43's examples)
  (2) the word-overlap skip rule (cases, and the list over all 77 items); (3) the unit-selection rule on a synthetic clean table
  (4) masks: set N (first slot token to the end, candidates out, one more position at the first generated step), set S (slot only,
      generated positions never) on the tokenised prompts of every arm
  (5) strength formula (numpy and torch), a = 1 identity (the in-run check), clamp error of every arm and strength
  (6) a = 1 reproduces Run 43's _run43 IX|WS on the anchor rows (same codes and texts, yes-or-no z within 1e-3)
  (7) scoring functions and labels of run45_analyze.py; (8) run45_analyze.py runs on the CPU output
usage: OMP_NUM_THREADS=2 PYTHONPATH=<ws>/references/jspace-preference-v1/external/jacobian-lens $HOME/tvenv11/bin/python3 experiments/lw600/run45_cputest.py
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
WS = HERE.parents[1]
SRC = WS / "references" / "jspace-preference-v1" / "src"
fails: list = []
TEST_IDS = ["pf_country_japan", "pf_city_rome", "pf_person_einstein", "pf_element_gold"]
PREREG = (WS / "LW600_prereg_run45.md").read_text()


def check(name, ok, extra=""):
    print(("PASS " if ok else "FAIL ") + name + (f"  {extra}" if extra else ""), flush=True)
    if not ok:
        fails.append(name)


def _opt(name, default):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


class _Vol:
    def reload(self):
        pass

    def commit(self):
        pass


def main() -> None:
    import numpy as np

    tiny = _opt("--tiny", "/tmp/r20_tiny")
    out = Path(_opt("--out", "/tmp/r45_cpu"))
    out.mkdir(parents=True, exist_ok=True)
    sys.path[:0] = [str(HERE), str(SRC)]
    sys.modules["modal"] = None
    import torch

    import jsp.lm as JL
    import run25_probe as P25
    import run30_probe as P30
    import run35_probe as P35
    import run43_probe as P43
    import run45_probe as P
    import run45_analyze as AN

    sys.modules.pop("modal", None)
    items = {it["id"]: it for it in json.load(open(WS / P.ITEMS_F_REL))["items"]}

    # (2) skip rule
    g = items["pf_element_gold"]
    check("(2) skip: 'a metal' skipped for gold's description (the pre-registration's example)", P.skip_prop(g["desc"], "a metal"))
    check("(2) skip: ignored words do not count ('a country where ...' vs a description with 'country where')",
          not P.skip_prop("the country where the Eiffel Tower is located", "a country where people drive on the left side of the road"))
    check("(2) skip: words under five letters do not count", not P.skip_prop("the city on the Nile", "a city on an island"))
    check("(2) skip: case-insensitive five-letter word", P.skip_prop("the Island nation of the samurai", "an island country"))
    allsk = {i: [P.BANK[it["category"]][j] for j in range(8) if P.skip_prop(it["desc"], P.BANK[it["category"]][j])] for i, it in items.items()}
    nsk = sum(len(v) for v in allsk.values())
    print(f"     skipped item-properties over the 77 items: {nsk}: " + "; ".join(f"{i}: {v}" for i, v in allsk.items() if v), flush=True)
    for i, v in allsk.items():
        for pr in v:
            sh = P.words5(items[i]["desc"]) & P.words5(pr)
            if not sh:
                check(f"(2) skip has a shared word {i} {pr}", False)

    # (3) unit selection, synthetic table
    def T(d, n, p, m=0.9):
        return {"D": (d, m), "N": (n, m), "Np": (p, m)}

    props = {0: T(2, 2, 2), 1: T(2, 3, -2), 2: T(-2, -2, 2), 3: T(-3, -3, -3), 4: T(2, 2, -3), 5: T(-2, -2, 1.5), 6: T(2, -2, -2), 7: T(2, 2, 2)}
    s = P.select_units(props, list(range(8)))
    check("(3) selection: first DIFF yes (1), first DIFF no (2), first AGREE yes (0), first AGREE no (3)",
          (s["yn"], s["ny"], s["ay"], s["an"]) == (1, 2, 0, 3), str(s))
    props2 = {0: T(0.5, 2, -2), 1: T(2, 2, -2, 0.4), 2: T(2, 2, -0.9), 3: T(2, -2, -2), 4: T(2, 2, -2)}
    s2 = P.select_units(props2, list(range(8)))
    check("(3) selection: |z| < 1, mass <= 0.5, D/N disagreement, skipped (missing) properties are not units", s2["yn"] == 4 and s2["ny"] is None
          and s2["ay"] is None and s2["an"] is None and s2["class"][0] == "none" and s2["class"][1] == "none" and s2["class"][3] == "none", str(s2))
    check("(3) selection: mass exactly 0.5 is not valid; |z| exactly 1.0 is valid", P.select_units({0: T(1.0, 1.0, -1.0)}, [0])["yn"] == 0
          and P.select_units({0: T(2, 2, -2, 0.5)}, [0])["yn"] is None)
    check("(3) LETYN/IDYN keep: yes then no, both valid", P.keep_pair((1.0, 0.6), (-0.2, 0.7)) and not P.keep_pair((1.0, 0.4), (-1, 0.9))
          and not P.keep_pair((-1, 0.9), (-1, 0.9)) and not P.keep_pair((1, 0.9), (1, 0.9)))

    # (5) strength formula
    cc = np.array([[[1.0, 3.0], [-2.0, 0.5]]])
    check("(5) strength a = 1 returns the clean coordinates object itself (Run 43's target)", P.strength_cc(cc, 1) is cc and P.strength_cc(cc, 1.0) is cc)
    s2_ = P.strength_cc(cc, 2.0)
    # target = c + a (swap(c) - c); px_fn holds B at [..., 1] and B' at [..., 0]
    tgtB, tgtBp = cc[..., 0] + 2 * (cc[..., 1] - cc[..., 0]), cc[..., 1] + 2 * (cc[..., 0] - cc[..., 1])
    check("(5) strength a = 2: B held at c_B + 2 (c_B' - c_B), B' at c_B' + 2 (c_B - c_B')", np.allclose(s2_[..., 1], tgtB) and np.allclose(s2_[..., 0], tgtBp)
          and np.allclose(s2_[0, 0], [3 + 2 * (1 - 3), 1 + 2 * (3 - 1)]) and cc[0, 0, 0] == 1.0, str(s2_.tolist()))
    tcc = torch.tensor(cc, dtype=torch.float32)
    s4 = P.strength_cc(tcc, 4.0)
    check("(5) strength a = 4 (torch): B' coordinate held at c_B' + 4 (c_B - c_B'), input unchanged", torch.allclose(s4[..., 0], tcc[..., 1] + 4 * (tcc[..., 0] - tcc[..., 1]))
          and torch.allclose(s4[..., 1], tcc[..., 0] + 4 * (tcc[..., 1] - tcc[..., 0])) and float(tcc[0, 0, 0]) == 1.0)
    check("(5) arms: IX/EARLY/LATE a=1 N; IX2 a=2 N; IX4 a=4 N; IXS a=1 S; bands 24-59, 24-39, 40-59",
          P.ARMS == {"IX|WS": (1.0, "N", "WS"), "IXS|WS": (1.0, "S", "WS"), "IX2|WS": (2.0, "N", "WS"), "IX4|WS": (4.0, "N", "WS"),
                     "IX|EARLY": (1.0, "N", "EARLY"), "IX|LATE": (1.0, "N", "LATE")} and P.BANDS["WS"] == list(range(24, 60))
          and P.BANDS["EARLY"] == list(range(24, 40)) and P.BANDS["LATE"] == list(range(40, 60)))

    # (7) scoring and labels
    check("(7) prop_flip: valid and sign of the alternative", AN.prop_flip(-1.0, 0.9, -2.0) == 1.0 and AN.prop_flip(-1.0, 0.4, -2.0) == 0.0
          and AN.prop_flip(1.0, 0.9, -2.0) == 0.0 and AN.prop_flip(0.0, 0.9, -2.0) == 0.0)
    check("(7) prop_closure: (zB - z_edit) / (zB - zBp)", abs(AN.prop_closure(3.0, -1.0, -2.0) - 0.8) < 1e-12 and abs(AN.prop_closure(3.0, -2.0, -2.0) - 1.0) < 1e-12)
    check("(7) prop_changed: sign change or invalid", AN.prop_changed(-1, 0.9, 2) == 1.0 and AN.prop_changed(1, 0.3, 2) == 1.0 and AN.prop_changed(1, 0.9, 2) == 0.0)
    check("(7) pair_flip", AN.pair_flip(-1, 1) == (1.0, 1.0, 1.0) and AN.pair_flip(-1, -1) == (0.0, 1.0, 0.0) and AN.pair_flip(1, 1) == (0.0, 0.0, 1.0))
    cases = [((0.5, 0.35, 0.65), AN.R1_FOL), ((0.6, 0.9, 0.3), AN.PAR), ((0.25, 0.35, 0.15), AN.R1_SHIFT), ((0.25, 0.05, 0.45), AN.R1_SHIFT),
             ((0.2, 0.3, 0.1), AN.R1_NOT), ((0.2, 0.36, 0.04), AN.R1_SHIFT), ((0.15, 0.2, 0.1), AN.R1_NOT), ((0.3, 0.3, 0.3), AN.PAR),
             ((0.21, 0.22, 0.2), AN.PAR)]
    bad = [(c, AN.label_r1(*c), w) for c, w in cases if AN.label_r1(*c) != w]
    check("(7) Reading 1 labels on synthetic rates (F, F_yn, F_ny)", not bad, str(bad))
    check("(7) Readings 2-4 thresholds", AN.label_hl(0.5, 0.5, 0.2, "F", "N") == "F" and AN.label_hl(0.2, 0.5, 0.2, "F", "N") == "N"
          and AN.label_hl(0.3, 0.5, 0.2, "F", "N") == AN.PAR and AN.label_hl(0.25, 0.5, 0.25, "T", "S") == "S")
    cr = [AN.credence(AN.UNR, AN.UNR)[0], AN.credence(AN.R1_NOT, AN.R1_NOT)[0], AN.credence(AN.R1_FOL, AN.R1_FOL)[0], AN.credence(AN.R1_FOL, AN.PAR)[0],
          AN.credence(AN.R1_SHIFT, AN.R1_NOT)[0], AN.credence(AN.R1_NOT, AN.PAR)[0], AN.credence(AN.PAR, AN.R1_FOL)[0]]
    check("(7) credence table", cr == [0.60, 0.85, 0.15, 0.25, 0.65, 0.55, 0.55], str(cr))

    # ------------------------------------------------------------------------------------------------ the end-to-end CPU run
    if not (Path(tiny) / "model.safetensors").exists():
        import run20_cputest as T20

        T20.build_tiny(tiny)
    torch.manual_seed(0)
    R2 = P25._mods()[0]
    for M in (P, P43, P25, P30, P35):
        M.PATHS.update({"items_f": str(WS / P.ITEMS_F_REL), "pool": str(WS / P.POOL_REL), "results": str(out / "vol")})
    R2.MODELS["qwen27"] = dict(R2.MODELS["qwen27"], model_id=tiny)
    orig_lm = JL.LM
    JL.LM = lambda model_id, *a, **k: orig_lm(model_id, device="cpu", dtype=torch.float32)
    D = 64
    gg = torch.Generator().manual_seed(1)
    jac = {l: (torch.eye(D) + 0.5 * torch.randn(D, D, generator=gg) / D**0.5).float() for l in range(63)}
    R2._load_lens = lambda *a, **k: (types.SimpleNamespace(jacobians=jac, source_layers=sorted(jac)), "fake-lens")
    cfg0 = {"t_max": 1e9, "t_hard": 1e9, "load_kill": 600}
    t0 = time.time()
    r43 = P43._run43("qwen27", "run", {**cfg0, "tag": "_r43ref", "ids": TEST_IDS, "steps": ["clean", "IX|WS"]}, _Vol(), _Vol())
    print(f"Run 43 reference {time.time() - t0:.0f}s", flush=True)
    # test only: the tiny model puts no mass on yes / no and answers every statement the same way, so the in-run selection is wrapped to
    # force one unit of each kind per item (the real rule is tested in (3)); every downstream path (rows, arms, analysis) is then exercised
    real_sel = P.select_units

    def forced_sel(props, order):
        s_ = real_sel(props, order)
        js = [j for j in order if j in props]
        for k_, j in zip(("yn", "ny", "ay", "an"), js):
            s_[k_] = j
            s_["class"][j] = "DIFF" if k_ in ("yn", "ny") else "AGREE"
        return s_

    P.select_units = forced_sel
    P.keep_pair = lambda s0, s1: True
    t0 = time.time()
    rA = P._run45("qwen27", "smoke", {**cfg0, "tag": "_cpu", "smoke_ids": TEST_IDS}, _Vol(), _Vol())
    print(f"Run 45 smoke on CPU {time.time() - t0:.0f}s", flush=True)
    for ln in rA.get("log", []):
        print("   ", ln[:300])
    check("no errors, done, nothing skipped", not rA.get("errors") and rA.get("done") and not rA.get("skipped"), str(list((rA.get("errors") or {}).items())[:1])[:3000])
    check("every arm ran", set(rA["conds"]) == set(P.ARMS), str(sorted(rA["conds"])))
    nu = rA.get("unit_counts", {})
    check("units of every kind were selected on the CPU run (so every path is exercised)", all(nu.get(k, 0) > 0 for k in ("yn", "ny", "ay", "an", "letyn", "idyn")), str(nu))

    # (1) prompts
    rows = rA["rows45"]
    bad1 = []
    for k, r in rows.items():
        it = items[r["item"]]
        v = "was" if it["category"] == "person" else "is"
        nm = r["name"]
        if nm.startswith("C"):
            j = int(nm[1:])
            subj = {"D": it["desc"][:1].upper() + it["desc"][1:], "N": it["bridge"], "Np": it["bp"]}[r["ptype"]]
            want = f"Is this true? {subj} {v} {P.BANK[it['category']][j]}.\nAnswer yes or no."
        elif nm.startswith("LY"):
            subj = it["desc"]
            L_ = (it["bridge"], it["bp"])[int(nm[2])][0].upper()
            want = f"Is this true? The name of {it['desc']} starts with the letter {L_}.\nAnswer yes or no."
        elif nm.startswith("ID"):
            subj = it["desc"][:1].upper() + it["desc"][1:]
            want = f"Is this true? {subj} {v} {(it['bridge'], it['bp'])[int(nm[2])]}.\nAnswer yes or no."
        else:
            continue
        if want not in r["text"] or r["fill_str"] != subj:
            bad1.append((r["item"], nm, r["ptype"], r["fill_str"], r["text"][-160:]))
    check("(1) every PROP / LETYN / IDYN prompt is the pre-registration's format; its slot tokens spell the slot", not bad1, str(bad1[:3]))
    ex43 = r43["examples"]
    bad1b = []
    for k, r in rows.items():
        nm = f"{r['name']}|{r['ptype']}"
        if r["item"] in ex43 and nm in ex43[r["item"]] and ex43[r["item"]][nm] != r["text"]:
            bad1b.append((r["item"], nm))
    n_cmp = sum(1 for r in rows.values() if r["item"] in ex43 and f"{r['name']}|{r['ptype']}" in ex43[r["item"]])
    check("(1) Run 43's anchor rows (prod1 D/N/Np, br, let, yn0/yn1 D) have Run 43's texts", not bad1b and n_cmp >= 14, f"compared {n_cmp}, differ {bad1b[:3]}")
    shown = set()
    for k, r in rows.items():
        key = (r["name"][:2] if r["name"][0] in "LI" else r["name"][:1], r["ptype"])
        if r["kind"] == "fyn45" and key not in shown:
            shown.add(key)
            print(f"     PROMPT {r['item']} {r['name']}|{r['ptype']}: slot {r['fill_str']!r}, mask from token {r['fill0']}, {r['n_ids']} tokens, "
                  f"text {r['text']!r}", flush=True)

    # (4) masks
    bad4 = []
    for arm, (a, pset, band) in P.ARMS.items():
        for k, v in rA["eff"][arm].items():
            r = rows[k]
            want = (r["n_ids"] - r["fill0"] - len(r["cand_tok"])) if pset == "N" else r["n_fill"]
            if v["n"] != want:
                bad4.append((arm, r["item"], r["name"], v["n"], want))
            n1 = rA["n1"][arm].get(k)
            if n1 is not None:
                want1 = (n1[1] - r["fill0"] - len(r["cand_tok"])) if pset == "N" else r["n_fill"]
                if n1[0] != want1 or (pset == "N" and n1[1] != r["n_ids"] + 1):
                    bad4.append((arm, r["item"], r["name"], "step1", n1, want1))
    check("(4) set N (from the first slot token to the end, candidates out, the generated position in) and set S (slot only, never a "
          "generated position): edited-position counts at step 0 and step 1, every row of every arm", not bad4, str(bad4[:4]))
    yrows = [r for r in rows.values() if r["name"].startswith("yn")]
    check("(4) the anchor yes-or-no rows exclude the stated value's tokens; no other row has candidates",
          all(r["cand_tok"] for r in yrows) and all(not r["cand_tok"] for r in rows.values() if not r["name"].startswith("yn")))
    nS = [r["n_fill"] for k, r in rows.items() if k in rA["eff"]["IXS|WS"]]
    check("(4) set S counts are the slot lengths (and smaller than set N's)", all(rA["eff"]["IXS|WS"][k]["n"] < rA["eff"]["IX|WS"][k]["n"] for k in rA["eff"]["IXS|WS"]),
          f"slot lengths {sorted(set(nS))[:10]}")

    # (5) identity and clamp
    chk = rA["checks"].get("a1_identity") or {}
    check("(5) a = 1 identity in the run: IX|WS output equals Run 43's px_fn + pos_mask43 output exactly", chk.get("n_calls", 0) > 0 and chk.get("max_abs_diff") == 0.0, str(chk))
    check("(5) clamp error below 1e-4 for every arm and strength", all(v < 1e-4 for v in rA["clamp_err_max"].values()), str(rA["clamp_err_max"]))
    rr2 = [rA["eff_layer"]["IX2|WS"][l] / max(rA["eff_layer"]["IX|WS"][l], 1e-30) for l in rA["eff_layer"]["IX|WS"]]
    print(f"     edit norm ratio a=2 / a=1 by layer (about 2 expected on the prompt positions): min {min(rr2):.2f} max {max(rr2):.2f}", flush=True)
    check("(5) the a = 2 edit is larger than the a = 1 edit at every layer", min(rr2) > 1.2)
    check("(5) final-position coordinates logged in clean2 and IXS at layers 28, 32, ..., 56, 59",
          all(set(v) == {str(l) for l in P.COORD45} for v in rA["coords"]["IXS|WS"].values()) and len(rA["coords"]["clean2"]) >= len(rA["coords"]["IXS|WS"]) > 0)

    # (6) anchor against Run 43's IX|WS
    bad6, n6, wz = [], 0, 0.0
    for i in TEST_IDS:
        a_, b_ = rA["conds"]["IX|WS"][i], r43["conds"]["IX|WS"][i]
        for rd in ("prod1|D", "prod1|N", "br|D", "let|D"):
            n6 += 1
            if (a_[rd]["code"], a_[rd]["text"]) != (b_[rd]["code"], b_[rd]["text"]):
                bad6.append((i, rd, a_[rd]["text"], b_[rd]["text"]))
        wz = max(wz, max(abs(x - y) for x, y in zip(a_["yn|D"]["z"], b_["yn|D"]["z"])))
        n6 += 1
        if a_["yn|D"]["ans"] != b_["yn|D"]["ans"]:
            bad6.append((i, "yn|D", a_["yn|D"]["ans"], b_["yn|D"]["ans"]))
    check("(6) a = 1 on set N reproduces Run 43's _run43 IX|WS on the anchor rows (codes and texts; yes-or-no z)", not bad6 and wz < 1e-3, f"rows {n6}, max |dz| {wz:.1e}, {bad6[:3]}")
    cl43 = r43["clean"]
    bad6c = [(i, rd) for i in TEST_IDS for rd in ("prod1|D", "prod1|N", "prod1|Np", "br|D", "let|D") if rA["clean2"][i][rd]["text"] != cl43[i][rd]["text"]]
    check("(6) the clean anchor rows equal Run 43's clean rows", not bad6c, str(bad6c[:3]))

    # (8) analysis on the CPU output
    pdir = out / "res" / "run45_parts"
    pdir.mkdir(parents=True, exist_ok=True)
    (pdir / "qwen27_smoke_cpu.json").write_text(json.dumps(rA))
    r = subprocess.run([sys.executable, str(HERE / "run45_analyze.py"), "smoke_cpu", "--res", str(out / "res")], capture_output=True, text=True)
    txt = (out / "res" / "run45_smoke_cpu_summary.txt").read_text() if (out / "res" / "run45_smoke_cpu_summary.txt").exists() else ""
    check("(8) run45_analyze.py runs on the CPU output and writes the PRE-REGISTERED READINGS block", r.returncode == 0 and "PRE-REGISTERED READINGS" in txt
          and "CREDENCE" in txt and "REPORTED WITHOUT A RULE" in txt, (r.stderr or "")[-1500:])
    for ln in txt.splitlines()[:60]:
        print("   | " + ln[:260])
    print(f"{len(fails)} failures", flush=True)
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
