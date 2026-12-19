"""CPU test of Run 53b (run53b_probe.py, run53b_analyze.py). No GPU, no Modal, nothing is spawned. Reuses run53_cputest.py's helpers (imported).

  (0) structure: every insertion into run53_probe._r53_main / _full_clean matches once; the patched sources only add lines (no line of Run 53's
      code is lost); _prefix_compare is replaced by _prefix_compare53b.
  (2) analysis: run53_cputest's synthetic files with addendum 2's records added: passes with small relative differences and the same
      selections; MECHANICAL FAILURE when 2% of first-layer prefix positions exceed 0.005, when the selections differ at 2% of positions, when a
      letter is the top token in fewer than 90% of clean rows, or when the clean letter mass is below 0.40; 0.45 passes (was a failure at 0.5).
  (3/4) tiny Qwen / Gemma (fake lens, smoke stage, test_keep_all, Run 53's tiny condition list): _run53b runs without errors; every value of
      Run 53 (W2, W1, W2-8, all choice streams, removed norms) equals an unpatched _run53 on the same items; the new records are present:
      per-position relative differences, the same-selection share at the band's first layer (1.0 expected on CPU for the clean prefix), the
      rounding-step counts, the W2 shuffled-layout pair, the clean top five per choice stream and in full_clean.
usage: OMP_NUM_THREADS=4 PYTHONPATH=<ws>/references/jspace-preference-v1/src:<ws>/references/jspace-preference-v1/external/jacobian-lens \\
       $HOME/tvenv11/bin/python experiments/lw600/run53b_cputest.py --part 0|2|3|4 [--sub run|ref] [--n 3]
"""
from __future__ import annotations

import contextlib
import difflib
import inspect
import io
import json
import sys
import textwrap
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
WS = HERE.parents[1]
SRC = WS / "references" / "jspace-preference-v1" / "src"
fails: list = []


def check(name, ok, extra=""):
    print(("PASS " if ok else "FAIL ") + name + (f"  {extra}" if extra else ""), flush=True)
    if not ok:
        fails.append(name)


def _opt(name, default):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


def load():
    sys.path[:0] = [str(HERE), str(SRC)]
    sys.modules["modal"] = None
    import run53b_probe as P

    sys.modules.pop("modal", None)
    return P


def only_adds(o: str, n: str, renames=()):
    o, n = textwrap.dedent(o).splitlines(), n.splitlines()
    bad = []
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(a=o, b=n, autojunk=False).get_opcodes():
        if tag in ("equal", "insert"):
            continue
        for ln in o[i1:i2]:
            if tag == "delete" or not any(x == ln or any(x == ln.replace(a, b) for a, b in renames) for x in n[j1:j2]):
                bad.append(ln)
    return bad


def part0(P):
    ms, fs = P.patched_sources()
    b1 = only_adds(inspect.getsource(P.P53._r53_main), ms, (("_r53_main(", "_r53_main_b("),))
    b2 = only_adds(inspect.getsource(P.P53._full_clean), fs, (("_full_clean(", "_full_clean_b("),))
    check("(0) the patched _r53_main and _full_clean only add lines to Run 53's", not b1 and not b2, f"{b1[:2]} {b2[:2]}")
    check("(0) insertion counts (main 6 incl. rename, full_clean 4 incl. rename)", len(P.EDITS_MAIN) == 6 and len(P.EDITS_FULL) == 4)
    P.P53.install("qwen27")
    P.build_run53b()
    check("(0) _prefix_compare replaced; patched main installed as Run 53's harness entry", P.P53._prefix_compare is P._prefix_compare53b
          and P.P34.__dict__["_R53_MAIN"] is P._r53b_main and P.P53._full_clean is P.P53.__dict__["_full_clean_b"])
    import torch

    A = torch.tensor([[1.0, 2.0, 100.0, -3.0]], dtype=torch.bfloat16).float()
    B = A.clone()
    B[0, 2] = 100.5  # bf16 step at 100 is 0.5
    B[0, 1] = 2.03125  # 2 steps of 0.015625
    u = P._ulp_stats(A, B, torch.bfloat16)
    check("(0) rounding-step counts on bf16 values", u["n_diff"] == 2 and u["steps_1"] == 1 and u["steps_2"] == 1 and u["max_steps"] == 2, str(u))


def add_53b(r, rel_bad=0.0, sel_bad=0.0, top_bad=0.0, mass=None):
    """addendum 2's records added to a run53_cputest synthetic result"""
    R = r["r53"]
    n = len(R["items"])
    for key, ent in R["prefix_check"].items():
        for l, e in ent.items():
            npos = 400
            nb = int(round(rel_bad * npos))
            e["rel"] = [0.0005] * (npos - nb) + [0.02] * nb
            if key.endswith("L0mean"):
                e["rel_last"] = [0.3] * 20
            if key != "clean":
                ns = int(round(sel_bad * npos))
                e["sel_same"] = [npos - ns, npos]
                e["ulp"] = {"n_el": 1000, "n_diff": 10, "steps_1": 9, "steps_2": 1, "steps_3-4": 0, "steps_>4": 0, "max_steps": 2.0}
    nt = int(round(top_bad * n))
    R["checks"]["letters"] = {"single": True, "A": [7], "B": [8]}
    R["conds"]["clean"]["CH2"]["top"] = [[9, 9] if j < nt else [7, 8] for j in range(n)]
    if mass is not None:
        R["conds"]["clean"]["CH2"]["pA"] = [[mass / 2, mass / 2]] * n
        R["conds"]["clean"]["CH2"]["pB"] = [[mass / 2, mass / 2]] * n
    return r


def part2():
    sys.path[:0] = [str(HERE)]
    import run53_cputest as T
    import run53b_analyze as AN

    def run(r, ref, forms):
        AN.OUT.clear()
        r34 = {"conds": {f"{st}|{b34}|OWNB|mean": {"vals": list(r["r53"]["conds"][f"{b}|BOUT"][s]["vals"]), "acc": 1.0}
                         for b, b34 in AN.R34D.items() for s, st in (("W2", "two"), ("W1", "one"))}}
        with contextlib.redirect_stdout(io.StringIO()):
            out = AN.analyse_model("qwen27", r, forms, ref, r34, None, False, {})
        return "\n".join(AN.OUT), out

    n = 60
    half, F = set(range(30)), set(range(60))
    plan = {"EARLY-O": {"L0mean": {"said": half, "ch": F}}}

    def case(**kw):
        r, ref, forms = T.syn_result("qwen27", n, plan)
        # the synthetic prefix entries are keyed at layer 24; make 24 the first layer of EARLY-O
        r["bands"]["EARLY-O"] = list(range(24, 40))
        return run(add_53b(r, **kw), ref, forms)

    txt, out = case()
    check("(2) addendum 2 records within the lines: MECHANICAL CHECKS PASS, labels made", "MECHANICAL CHECKS PASS" in txt and "LABEL READING 1" in txt,
          txt[txt.find("MECHANICAL"):txt.find("MECHANICAL") + 400])
    check("(2) counts and letter mass printed beside the choice scores", "counts: kept 60 (CH2 rows)" in txt and "letter mass: CH2" in txt)
    txt, _ = case(rel_bad=0.02)
    check("(2) 2% of first-layer positions above 0.005 -> MECHANICAL FAILURE", "MECHANICAL FAILURE" in txt and "rel diff < 0.005" in txt)
    txt, _ = case(rel_bad=0.01)
    check("(2) exactly 1% above 0.005 -> passes (99% or more)", "MECHANICAL CHECKS PASS" in txt)
    txt, _ = case(sel_bad=0.02)
    check("(2) selections differ at 2% -> MECHANICAL FAILURE", "MECHANICAL FAILURE" in txt and "same ten vectors" in txt)
    txt, _ = case(top_bad=0.11)
    check("(2) a letter on top in 89% of rows -> MECHANICAL FAILURE", "MECHANICAL FAILURE" in txt and "top next token in >= 90%" in txt)
    txt, _ = case(mass=0.39)
    check("(2) clean letter mass 0.39 -> MECHANICAL FAILURE", "MECHANICAL FAILURE" in txt and "median letter mass >= 0.40" in txt)
    txt, _ = case(mass=0.45)
    check("(2) clean letter mass 0.45 -> passes", "MECHANICAL CHECKS PASS" in txt)


def part_tiny(P, mk: str, sub: str):
    sys.path[:0] = [str(HERE)]
    import run53_cputest as T

    import torch

    import jsp.lm as JL

    P53, P34 = P.P53, P.P34
    OLD = P34.import_old(str(WS / P34.OLD_REL))
    orig_lm = JL.LM
    JL.LM = lambda model_id, *a, **k: orig_lm(model_id, device="cpu", dtype=torch.float32)
    Dd = 64
    g = torch.Generator().manual_seed(1)
    nl = 63 if mk == "qwen27" else 62
    jac = {l: (torch.eye(Dd) + 0.5 * torch.randn(Dd, Dd, generator=g) / Dd**0.5).float() for l in range(nl)}
    fake = types.SimpleNamespace(jacobians=jac, source_layers=sorted(jac))
    tiny = "/tmp/r20_tiny" if mk == "qwen27" else "/tmp/r47_tiny"
    OLD._load_lens = lambda *a, **k: (fake, "fake-lens")
    OLD.MODELS[mk] = dict(OLD.MODELS[mk], model_id=tiny)
    out = Path(f"/tmp/r53_cpu_{mk}")  # run53_cputest's folder: its checked / foils files for the tiny tokenizer (part 3/4 --sub run there)
    D = SRC / "jsp" / "data"
    paths = {"mh": str(D / "lens-eval-multihop.json"), "ps": str(D / "probe-swap.json"), "items22": str(WS / P34.ITEMS22_REL), "results": str(out / "vol53b"),
             "old_res": str(WS / P34.OLD_RES_REL)}
    band_a, band_b = ("MID", "EARLY-O") if mk == "qwen27" else ("LATE-W", "EARLY")
    conds53 = ["clean"] + [f"{band_a}|{a}" for a in ("L0mean", "L0zero", "rand_raw", "noise2", "basis8")] + [f"{band_b}|{a}" for a in ("L0mean", "BOUT")]
    cfg = {"tag": "_cpu53b", "t_max": 1e9, "t_hard": 1e9, "test_keep_all": True, "paths": paths, "old_path": str(WS / P34.OLD_REL), "smoke_n": int(_opt("--n", "3")),
           "paths53": {"foils": str(out / "foils.json"), "checked": str(out / "checked.json")}, "conds53": conds53}
    if sub == "run":
        r = P._run53b(mk, "smoke", cfg, T._Vol(), T._Vol())
        (out / "r53b_run.json").write_text(json.dumps(r))
        R = r["r53"]
        check(f"(3/4) {mk} tiny: _run53b no errors, done, {len(conds53)} conditions", not R["errors"] and not r["errors"] and r.get("done") and list(R["conds"]) == conds53,
              str(list(R["errors"].items())[:1])[:2000])
        pc = R["prefix_check"]
        fa = str(P34.BANDS[band_a][0])
        e = pc[f"{band_a}|L0mean"][fa]
        check(f"(3/4) {mk} tiny: first-layer records (rel per position, same-selection share, rounding steps)", len(e["rel"]) > 0 and e.get("sel_same") and e["sel_same"][1] > 0
              and "ulp" in e and len(e["rel_last"]) > 0, f"sel {e.get('sel_same')} ulp {e.get('ulp')} rel max {max(e['rel'])}")
        print(f"    {band_a}|L0mean first layer: same selection {e['sel_same']}, rel max {max(e['rel']):.3g}; L0zero {pc[f'{band_a}|L0zero'][fa].get('sel_same')}")
        sh = R.get("w2_shuffle") or {}
        check(f"(3/4) {mk} tiny: W2 shuffled-layout pair recorded for the L0 arms", set(sh) == {f"{band_a}|L0mean", f"{band_a}|L0zero", f"{band_b}|L0mean"}
              and all(len(v["rel"]) > 0 for x in sh.values() for v in x["layers"].values()), str(sorted(sh)))
        print("    shuffle:", {k: {l: round(max(v["rel"]), 6) for l, v in x["layers"].items()} for k, x in sh.items()})
        t5 = {s: R["conds"]["clean"][s].get("top5") for s in ("CH2", "CH2SB", "CH1", "CHB")}
        check(f"(3/4) {mk} tiny: clean top five per choice stream and in full_clean; top token per full_clean row", all(v and len(v) == 5 for v in t5.values())
              and len(R["full_clean"].get("top5") or []) == 5 and all(len(d.get("top") or []) == 2 for d in R["full_clean"]["items"]), str(t5["CH2"]))
        return
    r = json.loads((out / "r53b_run.json").read_text())
    r0 = P53._run53(mk, "smoke", dict(cfg, tag="_cpu53b_ref"), T._Vol(), T._Vol())
    A, B = r["r53"]["conds"], r0["r53"]["conds"]
    diff = []
    for c in conds53:
        for s in ("W2", "W1"):
            for k in ("vals", "pred", "removed_old", "logit"):
                if A[c][s].get(k) != B[c][s].get(k):
                    diff.append((c, s, k))
        if A[c]["W2_8"]["gen"] != B[c]["W2_8"]["gen"]:
            diff.append((c, "W2_8"))
        for s in ("CH2", "CH2SB", "CH1", "CHB"):
            for k in ("lA", "lB", "pA", "pB", "removed_old", "removed_app", "letter_skip_share_app_cells"):
                if A[c][s].get(k) != B[c][s].get(k):
                    diff.append((c, s, k))
    fc_same = all(a["lA"] == b["lA"] and a["lB"] == b["lB"] for a, b in zip(r["r53"]["full_clean"]["items"], r0["r53"]["full_clean"]["items"]))
    check(f"(3/4) {mk} tiny: every Run 53 value equals an unpatched _run53 on the same items (written, eight-token, choice, removed norms, full_clean)",
          not diff and fc_same, str(diff[:6]))


def main() -> None:
    part = _opt("--part", "0")
    if part == "2":
        part2()
    else:
        P = load()
        if part == "0":
            part0(P)
        elif part == "3":
            part_tiny(P, "qwen27", _opt("--sub", "run"))
        elif part == "4":
            part_tiny(P, "gemma27", _opt("--sub", "run"))
    print(f"\n{len(fails)} failure(s): {fails}" if fails else "\nALL PASS")


if __name__ == "__main__":
    main()
