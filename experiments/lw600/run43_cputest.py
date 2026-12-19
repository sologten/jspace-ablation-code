"""CPU end-to-end test of experiments/lw600/run43_probe.py (Run 43). No GPU, no Modal, nothing is spawned. Tiny model with Qwen3.6-27B's
architecture and the real tokenizer (run20_cputest.build_tiny at /tmp/r20_tiny), a random fake J-lens (layers 0-62), the real item file.
  (1) Run 35's own _run35 (steps clean, PXN|24-59) on the Run 35 items of the test set and, separately, on its Run 36 items: Run 43's anchor
      step must equal them (scores, texts, edited-position counts), and Run 43's Described prod1 / choice rows must have Run 35's texts and masks.
  (2) Masks, every prompt type and reader: the mask starts at the first token of the filler (the filler's tokens spell it), covers every later
      position (step-0 count = tokens - first filler token - candidate tokens, at every band layer; at the first generated step one more), and
      excludes exactly the candidate tokens (they spell the listed answers / the stated value).
  (3) Answer part and remainder: the PX edit equals Run 30's px_fn edit, part + remainder = the edit, the remainder is orthogonal to every
      answer-form lens row (inner products with them unchanged).
  (4) The answer exchange uses the asked relation's two answers (per row).
  (5) Coordinate logs; t_max guard; all 77 items build (rows only); run43_analyze.py runs.
usage: OMP_NUM_THREADS=2 PYTHONPATH=<ws>/references/jspace-preference-v1/external/jacobian-lens <tvenv11>/bin/python3 experiments/lw600/run43_cputest.py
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
    tiny = _opt("--tiny", "/tmp/r20_tiny")
    out = Path(_opt("--out", "/tmp/r43_cpu"))
    out.mkdir(parents=True, exist_ok=True)
    sys.path[:0] = [str(HERE), str(SRC)]
    sys.modules["modal"] = None
    import torch

    import jsp.lm as JL
    import run25_probe as P25
    import run30_probe as P30
    import run35_probe as P35
    import run43_probe as P

    sys.modules.pop("modal", None)
    if not (Path(tiny) / "model.safetensors").exists():
        import run20_cputest as T20

        T20.build_tiny(tiny)
    torch.manual_seed(0)
    R2 = P25._mods()[0]
    for M in (P, P25, P30, P35):
        M.PATHS.update({"items_f": str(WS / P.ITEMS_F_REL), "pool": str(WS / P.POOL_REL), "results": str(out / "vol")})
    R2.MODELS["qwen27"] = dict(R2.MODELS["qwen27"], model_id=tiny)
    orig_lm = JL.LM
    JL.LM = lambda model_id, *a, **k: orig_lm(model_id, device="cpu", dtype=torch.float32)
    D = 64
    g = torch.Generator().manual_seed(1)
    jac = {l: (torch.eye(D) + 0.5 * torch.randn(D, D, generator=g) / D**0.5).float() for l in range(63)}
    R2._load_lens = lambda *a, **k: (types.SimpleNamespace(jacobians=jac, source_layers=sorted(jac)), "fake-lens")
    cfg0 = {"t_max": 1e9, "t_hard": 1e9, "load_kill": 600}
    items = {it["id"]: it for it in json.load(open(WS / P.ITEMS_F_REL))["items"]}

    ids35 = [i for i in P25.E_IDS if i in TEST_IDS]
    ids36 = [i for i in P.R36_IDS if i in TEST_IDS]
    t0 = time.time()
    ref = {"r35": P35._run35("qwen27", "run", {**cfg0, "tag": "_r35ref", "ids": ids35, "steps": ["clean", "PXN|24-59"]}, _Vol(), _Vol()),
           "r36": P35._run35("qwen27", "run", {**cfg0, "tag": "_r36ref", "ids": ids36, "steps": ["clean", "PXN|24-59"]}, _Vol(), _Vol())}
    print(f"Run 35 references ({ids35}, {ids36}) {time.time() - t0:.0f}s", flush=True)
    t0 = time.time()
    rA = P._run43("qwen27", "smoke", {**cfg0, "tag": "_cpu", "smoke_ids": TEST_IDS}, _Vol(), _Vol())
    print(f"Run 43 smoke on CPU {time.time() - t0:.0f}s", flush=True)
    for ln in rA.get("log", []):
        if " PROMPT " in ln or " ARM " in ln or " CLEAN " in ln:
            continue
        print("   ", ln[:400])
    check("no errors, done, nothing skipped", not rA.get("errors") and rA.get("done") and not rA.get("skipped"), str(list((rA.get("errors") or {}).items())[:1])[:3000])
    check("every arm ran", set(rA["conds"]) == set(P.ARMS) and bool(rA["anchor"]), str(sorted(rA["conds"])))

    # (1) anchor
    w, same, n, badn = 0.0, 0, 0, []
    for g_, r35 in ref.items():
        A_ = rA["anchor"][g_]["recs"]
        R_ = r35["conds"]["PXN|24-59"]
        for i in A_:
            for k in ("prod1|chat", "prod1|raw", "br|chat"):
                w = max(w, abs(A_[i][k]["lo"] - R_[i][k]["lo"]))
                same += int(A_[i][k]["text"] == R_[i][k]["text"] and A_[i][k]["code"] == R_[i][k]["code"])
                n += 1
            for k in ("prodcand1|chat", "prodcand1|raw"):
                w = max(w, max(abs(x - y) for x, y in zip(A_[i][k]["lo"], R_[i][k]["lo"])))
                same += int(A_[i][k]["text"] == R_[i][k]["text"])
                n += 1
            for k in ("choice1|chat", "choice1|raw", "entity|chat"):
                w = max(w, max(abs(x - y) for x, y in zip(A_[i][k]["z"], R_[i][k]["z"])))
        # edited positions per anchor row against Run 35's own eff (row matched by item and name)
        mine = rA["anchor"][g_]["n_edit"]
        rows_a = rA["rows_anchor"]
        theirs = {(v["item"], v["name"]): r35["eff"]["PXN|24-59"].get(k) for k, v in r35["rows"].items()}
        for k, v in rows_a.items():
            if k not in mine:
                continue
            t_ = theirs.get((v["item"], v["name"]))
            if t_ is None or any(x[0] != mine[k] for x in t_.values()):
                badn.append((g_, v["item"], v["name"], mine[k], None if t_ is None else sorted({x[0] for x in t_.values()})))
    check("(1) anchor equals Run 35's own PXN|24-59 (Run 35 and Run 36 item sets): scores, codes and texts", w < 1e-4 and same == n, f"max |d| {w:.1e}, equal {same}/{n}")
    check("(1) anchor edited-position counts equal Run 35's set N, every row and layer", not badn, str(badn[:4]))
    r43rows = rA["rows43"]
    eff = rA["eff"]
    k43 = {(v["item"], f"{v['name']}|{v['ptype']}"): k for k, v in r43rows.items()}
    bad1 = []
    for g_, r35 in ref.items():
        theirs = {(v["item"], v["name"]): k for k, v in r35["rows"].items()}
        ex = r35["examples"]
        i0 = r35["ids"][0]
        for mine_nm, their_nm in (("prod1|D", "prod1|chat"), ("ch0|D", "ch0|chat"), ("ch1|D", "ch1|chat"), ("br|D", "br|chat")):
            if rA["examples"].get(i0, {}).get(mine_nm) != ex.get(their_nm):
                bad1.append(("text", i0, mine_nm))
        for i in r35["ids"]:
            for mine_nm, their_nm in (("prod1|D", "prod1|chat"), ("ch0|D", "ch0|chat"), ("ch1|D", "ch1|chat"), ("br|D", "br|chat")):
                km, kt = k43.get((i, mine_nm)), theirs.get((i, their_nm))
                nm_ = eff["IX|WS"].get(km, {}).get("n")
                nt_ = sorted({x[0] for x in r35["eff"]["PXN|24-59"][kt].values()})
                if [nm_] != nt_:
                    bad1.append(("n", i, mine_nm, nm_, nt_))
    check("(1) Run 43's Described prod1, choice and bridge-report rows have Run 35's texts and Run 35's set-N edited-position counts", not bad1, str(bad1[:4]))

    # (2) masks
    bad2, shown = [], 0
    for k, v in r43rows.items():
        it = items[v["item"]]
        fill = {"D": it["desc"], "N": it["bridge"], "DN": f"{it['desc']}, {it['bridge']},", "Np": it["bp"]}[v["ptype"]]
        if v["fill_str"].strip() != fill:
            bad2.append(("filler spelling", v["item"], v["name"], v["ptype"], v["fill_str"], fill))
        r1 = it["relations"][0]
        want_c = []
        if v["name"].startswith("ch"):
            x, y = (r1["answer"], r1["fbp"]) if v["order"] == 0 else (r1["fbp"], r1["answer"])
            want_c = [x, y]
        elif v["name"].startswith("yn"):
            want_c = [r1["answer"] if v["order"] == 0 else r1["fbp"]]
        got_c = ["".join(t for t, w_ in v["cand_tok"] if w_ == q).strip() for q in range(len(want_c))]
        if got_c != want_c:
            bad2.append(("candidates", v["item"], v["name"], v["ptype"], got_c, want_c))
        if v["ptype"] == "Np":
            continue
        want = v["n_ids"] - v["fill0"] - v["n_cand"]
        for arm, ef in eff.items():
            if k in ef and ef[k]["n"] != want:
                bad2.append(("count", arm, v["item"], v["name"], v["ptype"], ef[k]["n"], want))
            if k in ef and len(ef[k]["rr"]) != len(P.BANDS[P.ARMS[arm][1]]):
                bad2.append(("layers", arm, v["item"], v["name"], len(ef[k]["rr"])))
        for arm, n1 in (rA.get("eff_n1") or {}).items():
            if k in n1 and n1[k][0] != n1[k][1] - v["fill0"] - v["n_cand"]:
                bad2.append(("step1", arm, v["item"], v["name"], v["ptype"], n1[k]))
        if shown < 30 and v["item"] in TEST_IDS[:2]:
            print(f"    {v['item']} {v['name']}|{v['ptype']}: mask from token {v['fill0']} {v['fill0_tok']!r}, filler {v['fill_str']!r}, {v['n_ids']} tokens, "
                  f"candidates {v['cand_tok']}, edited at step 0 (IX|WS) {eff['IX|WS'].get(k, {}).get('n')}, at step 1 {rA['eff_n1']['IX|WS'].get(k)}")
            shown += 1
    nrow = {pt: sum(1 for v in r43rows.values() if v["ptype"] == pt) for pt in ("D", "N", "DN", "Np")}
    check("(2) every prompt type and reader: the mask starts at the filler's first token (the filler tokens spell it exactly), covers every later "
          "position at every band layer of every arm (and one more at the first generated step), and excludes exactly the candidate tokens "
          "(which spell the listed answers / the stated value)", not bad2, f"rows per type {nrow}; {bad2[:4]}")
    n_step1 = {arm: len(v) for arm, v in (rA.get("eff_n1") or {}).items()}
    check("(2) the first-generated-step mask was checked on generated rows", all(v > 0 for v in n_step1.values()), str(n_step1))

    # (3) split
    dg = {a: rA["diag"][a] for a in ("APART|WS", "AREM|WS")}
    vals = [v for a in dg for x in dg[a].values() for v in x.values()]
    cmax = max(v[1] for v in vals)
    ipmax = max(v[2] for v in vals)
    smax = max(v[3] for v in vals)
    pxm = max(v[4] for v in vals)
    shr = [v[0] for v in vals]
    check("(3) the edit equals Run 30's px_fn edit as applied (max abs difference)", pxm == 0.0, f"{pxm:.1e}")
    check("(3) answer part + remainder = the edit (max relative error)", smax < 1e-6, f"{smax:.1e}")
    check("(3) the remainder leaves the inner products with every answer-form lens row unchanged: max |cos(d_R, a_i)|, max |<d_R, a_i>| / (||h|| ||a_i||)",
          cmax < 1e-5 and ipmax < 1e-6, f"{cmax:.1e}, {ipmax:.1e}")
    check("(3) answer part's energy share in [0, 1]", min(shr) >= -1e-6 and max(shr) <= 1 + 1e-6, f"[{min(shr):.3f}, {max(shr):.3f}]")

    # (4) AX
    bad4 = []
    for k, (rel, a_, b_) in rA["ax_rows"].items():
        v = r43rows[k]
        R = items[v["item"]]["relations"][rel - 1]
        if rel - 1 != v["rel"]:
            bad4.append(("rel", k))
        okA = {w.lower() for p in [R["answer"]] + R["accept"] for w in (p, p.split()[0])}
        okB = {w.lower() for p in [R["fbp"]] + R["fbp_accept"] for w in (p, p.split()[0])}
        if a_.strip().lower() not in okA or b_.strip().lower() not in okB:
            bad4.append((v["item"], v["name"], v["ptype"], a_, b_))
    ax_ok = set(rA["ax_rows"])
    nax = len([k for k in rA["eff"].get("AX|WS", {})])
    check("(4) the answer exchange's two rows are the asked relation's B answer and alternative answer (every AX row)", not bad4 and nax == len(ax_ok) > 0,
          f"{len(ax_ok)} rows; {bad4[:4]}")
    for k in list(rA["ax_rows"])[:6]:
        print(f"    AX {r43rows[k]['item']} {r43rows[k]['name']}|{r43rows[k]['ptype']}: {rA['ax_rows'][k]}")

    # (5) coordinates, t_max, all items, analysis
    co = rA["coords"]
    nprod = sum(1 for v in r43rows.values() if v["kind"] == "fprod" and v["ptype"] in ("D", "N", "DN"))
    check("(5) coordinates logged at layers 40-59 (clean and after the EARLY swap) for every prod row", all(len(co[a]) == nprod and all(
        set(x) == {str(l) for l in P.COORD_L} for x in co[a].values()) for a in ("clean", "IX|EARLY")), f"{nprod} rows")
    r0 = P._run43("qwen27", "smoke", {"tag": "_tmax", "t_max": 0.0, "load_kill": 600, "smoke_ids": TEST_IDS[:1]}, _Vol(), _Vol())
    check("(5) t_max 0: every step skipped", [s[0] for s in r0["skipped"]] == P.STEPS and not r0["conds"], str(r0["skipped"][:3]))
    rF = P._run43("qwen27", "run", {"tag": "_rows", "rows_only": True, "load_kill": 600}, _Vol(), _Vol())
    nF = {pt: sum(1 for v in rF["rows43"].values() if v["ptype"] == pt) for pt in ("D", "N", "DN", "Np")}
    check("(5) all 77 items build (fillers and candidates found by construction, contiguous, candidates after the filler); anchor rows for 34 + 43 items",
          rF["n"] == 77 and nF == {"D": 77 * 9, "N": 77 * 7, "DN": 77 * 3, "Np": 77 * 3} and len(rF["anchor_ids"]["r35"]) == 34 and len(rF["anchor_ids"]["r36"]) == 43,
          f"{nF}; AX dropped {len(rF['ax_dropped'])}; no forms {len(rF['no_forms'])}")
    print(f"    AX dropped item-relations: {rF['ax_dropped']}")
    print(f"    no answer forms: {rF['no_forms']}")
    badF = []
    for v in rF["rows43"].values():
        it = items[v["item"]]
        fill = {"D": it["desc"], "N": it["bridge"], "DN": f"{it['desc']}, {it['bridge']},", "Np": it["bp"]}[v["ptype"]]
        if v["fill_str"].strip() != fill:
            badF.append((v["item"], v["name"], v["ptype"], v["fill_str"]))
    check("(5) all 77 items: the filler tokens spell the filler exactly (every row)", not badF, str(badF[:4]))
    resd = out / "res" / "run43_parts"
    resd.mkdir(parents=True, exist_ok=True)
    (resd / "qwen27_smoke_cpu.json").write_text(json.dumps(rA))
    rcpu = {}
    for g_, r35 in ref.items():
        pth = out / f"ref_{g_}.json"
        pth.write_text(json.dumps(r35))
        rcpu[g_] = pth
    p = subprocess.run([sys.executable, str(HERE / "run43_analyze.py"), "smoke_cpu", "--res", str(out / "res"), "--r35", str(rcpu["r35"]), "--r36", str(rcpu["r36"])],
                       capture_output=True, text=True)
    print(p.stdout[-12000:])
    print(p.stderr[-3000:])
    check("(5) run43_analyze.py runs", p.returncode == 0)
    sj = out / "res" / "run43_smoke_cpu_summary.json"
    if sj.exists():
        s = json.load(open(sj))
        check("(5) analysis: anchor REPRODUCED against the CPU references; readings and credence printed", s["anchor"]["verdict"] == "REPRODUCED" and "H" in s["readings"],
              str(s["anchor"].get("mismatch"))[:400])
    synthetic(out)
    print(f"{len(fails)} failures", flush=True)
    sys.exit(1 if fails else 0)


def synthetic(out: Path) -> None:
    """(6) the pre-registered rules on synthetic results of 40 items (no model): the labels and the credence the rule text gives"""
    def make(fD, fN, fy, guard_r1=None):
        ids = [f"x{q:02d}" for q in range(40)]
        cl, ix = {}, {}
        for q, i in enumerate(ids):
            c, e = {}, {}
            for r in (1, 2, 3):
                for pt in ("D", "N", "DN"):
                    c[f"prod{r}|{pt}"] = {"code": "fB", "lo": -5.0, "text": "b"}
                    f_ = (fD[r - 1] if pt == "D" else fN) if pt != "DN" else 0.0
                    if r == 1 and pt == "D" and guard_r1 is not None:
                        f_ = guard_r1
                    fl_ = q < round(f_ * 40)
                    e[f"prod{r}|{pt}"] = {"code": "fBp" if fl_ else "fB", "lo": 5.0 if fl_ else -5.0, "text": "x"}
                c[f"prod{r}|Np"] = {"code": "fBp", "lo": 5.0, "text": "a"}
            for pt in ("D", "N"):
                c[f"ch|{pt}"] = {"z": [3.0, -3.0]}
                e[f"ch|{pt}"] = {"z": [3.0, -3.0]}
                c[f"yn|{pt}"] = {"z": [3.0, -3.0], "ans": ["yes", "no"]}
                e[f"yn|{pt}"] = {"z": [-3.0, 3.0] if (pt == "D" and q < round(fy * 40)) else [3.0, -3.0], "ans": ["no", "yes"]}
            c["br|D"] = {"code": "B", "lo": -5.0, "text": "B"}
            c["let|D"] = {"code": "B", "lo": -5.0, "text": "B"}
            cl[i], ix[i] = c, e
        return {"ids": ids, "groups": {i: ["country", "country"] for i in ids}, "clean": cl, "conds": {"IX|WS": ix},
                "token_ids": {"letters": {i: {"A": {}, "B": {}} for i in ids}}, "done": True}

    cases = [("a", make([0.9, 0.9, 0.9], 0.1, 0.6), ("THE SWAP IS SPECIFIC TO INFERRED ENTITIES", "THE SWAP MOVES EVERY QUESTION", "THE CHECK FOLLOWS"), 0.65),
             ("b", make([0.9, 0.9, 0.9], 0.85, 0.0), ("THE SWAP OVERRIDES THE NAME ON THE PAGE", "THE SWAP MOVES EVERY QUESTION", "THE CHECK DOES NOT FOLLOW"), 0.22),
             ("c", make([0.9, 0.3, 0.9], 0.1, 0.0), ("THE SWAP IS SPECIFIC TO INFERRED ENTITIES", "THE SWAP IS TIED TO SOME QUESTIONS", "THE CHECK DOES NOT FOLLOW"), 0.15),
             ("d", make([0.9, 0.9, 0.9], 0.1, 0.0), ("THE SWAP IS SPECIFIC TO INFERRED ENTITIES", "THE SWAP MOVES EVERY QUESTION", "THE CHECK DOES NOT FOLLOW"), 0.45),
             ("e", make([0.9, 0.9, 0.9], 0.7, 0.3), ("PARTIAL", "THE SWAP MOVES EVERY QUESTION", "PARTIAL"), 0.30),
             ("f", make([0.9, 0.9, 0.9], 0.1, 0.6, guard_r1=0.5), ("UNREADABLE", "UNREADABLE", "UNREADABLE"), 0.30)]
    for name, dd, want, H in cases:
        dpath = out / f"synth_{name}.json"
        dpath.write_text(json.dumps(dd))
        rd = out / f"synth_{name}"
        rd.mkdir(exist_ok=True)
        p = subprocess.run([sys.executable, str(HERE / "run43_analyze.py"), f"synth_{name}", "--a", str(dpath), "--res", str(rd)], capture_output=True, text=True)
        s = json.load(open(rd / f"run43_synth_{name}_summary.json")) if p.returncode == 0 else {}
        got = tuple(s.get("readings", {}).get(k, {}).get("label") for k in ("R1", "R2", "R3")) if s else None
        check(f"(6) synthetic case {name}: labels {want}, H {H}", got == want and s["readings"]["H"] == H, f"got {got}, H {s.get('readings', {}).get('H')} {p.stderr[-500:]}")


if __name__ == "__main__":
    main()
