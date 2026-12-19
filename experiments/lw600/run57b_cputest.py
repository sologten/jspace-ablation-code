"""CPU test of Run 57b (run57b_probe.py, run57b_analyze.py). No GPU, no Modal, nothing is spawned. Run in the builder's scratch copy of the code
(tiny random-weight models, the real tokenizers), not on the project computer.

  (0) structure: the production and smoke orders of the brief; W2BS conditions dispatched by the wrapper, every other condition passed to the
      harness's run_cond unchanged; the volume tags differ from Run 57's.
  (Q) reuse: a tiny-model smoke of Run 57b (--res) against the same smoke of Run 57 (--ref, run57_cputest part R): every condition Run 57b reuses
      is bit-identical (anchor conditions; the clean model on all pairs; every arm of the first pairs but MEAN-P, whose test run used other means);
      in Run 57b's smoke the plain-edit last-position pass equals run_cond's W2 bit for bit (logits of both answer tokens), W2-BS removed neither
      answer vector at the last position, its list check passed, and the ranks are recorded.
  (B) W2-BS on a tiny model with the real harness pieces (fake lens): activations at every position but the last are bit-identical to the plain
      edit's at every band layer, the widened list holds the two answer tokens at the last position only, and (mock lens that ranks the two
      answer tokens first) the plain edit removes both at the last position while W2-BS removes neither.
  (W) the all-pairs row list of run57_rows_v1.json (the real file, 96 pairs) keeps both questions of every pair in one half.
  (D) the analysis on synthetic results with known labels: Reading 1 (STILL DECIDES, NO LONGER DECIDES, PARTLY, PARTLY with NOISE NOT EXCLUDED),
      Reading 2 (PAIRS STILL PICKED, PAIRS NOT PICKED, PARTLY), Reading 3 (AHEAD, NOT AHEAD, BETWEEN), one unreadable case (UNREADABLE BY CHOICE
      with Reading 3 still read), the set-aside rule of the bootstrap, and that the smoke analysis computes no score under an arm.
usage: PYTHONPATH=<ws>/references/jspace-preference-v1/src:<ws>/references/jspace-preference-v1/external/jacobian-lens python3 \\
       experiments/lw600/run57b_cputest.py --part 0|Q|B|W|D [--res <57b tiny smoke json>] [--ref <57 tiny smoke json>] [--rows <run57_rows_v1.json>]
"""
from __future__ import annotations

import json
import sys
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
    import run57b_probe as P

    sys.modules.pop("modal", None)
    return P


def part0(P):
    o = P.order57b("qwen27")
    want = ["clean", "cuemask"] + [f"HEAVY|{a}" for a in ("L0mean", "rand_raw", "L0zero", "L0meanBS", "L0zeroBS", "W2BSmean", "W2BSzero", "MEANP", "noise2",
                                                          "basis32", "noise1.5", "basis24", "noise3", "basis48")] + \
        [f"LATE-P|{a}" for a in ("L0mean", "rand_raw", "L0zero", "W2ranks")] + ["end_shuffle"]
    check("(0) production order of the brief (and the second band's rank pass before the shuffled layout)", o == want, str(o))
    os_ = P.order57b("gemma27", smoke=True)
    check("(0) smoke order: every kind of arm at one dose on both bands, W2-BS included", "FULL|W2BSmean" in os_ and "FULL|W2BSzero" in os_ and "FULL|noise2" in os_
          and "FULL|basis32" in os_ and "EARLY|L0zero" in os_ and "cuemask" not in os_)
    seen = []
    rc = P._run_cond57b({}, lambda c: seen.append(c))
    for c in ("clean", "HEAVY|L0mean", "HEAVY|noise1.5", "HEAVY|MEANP", "HEAVY|L0meanBS"):
        rc(c)
    check("(0) every condition but W2-BS / W2ranks goes to the harness's run_cond unchanged", seen == ["clean", "HEAVY|L0mean", "HEAVY|noise1.5", "HEAVY|MEANP", "HEAVY|L0meanBS"])
    src = (HERE / "run57b_probe.py").read_text()
    check("(0) volume tags _r57bp / _r57b (Run 57's files are not touched)", 'tag="_r57bp"' in src and 'tag="_r57b"' in src and 'tag="_r57"' not in src)


def partQ(res, ref):
    a = json.loads(Path(res).read_text())
    b = json.loads(Path(ref).read_text())
    eq = lambda x, y: json.dumps(x, sort_keys=True) == json.dumps(y, sort_keys=True)  # noqa: E731
    keys = ("W2", "W2_8", "W1", "CH2", "CH2SB", "CH1", "CHB")

    def same(c1, c2):
        bad = []
        for k in keys:
            if k not in c1 and k not in c2:
                continue
            x, y = c1.get(k), c2.get(k)
            if x is None or y is None:
                bad.append(k)
                continue
            for f in ("vals", "lt", "ln", "ls", "gen", "gen_text", "lA", "lB", "pA", "pB", "top", "removed_old"):
                if f in x or f in y:
                    if not eq(x.get(f), y.get(f)):
                        bad.append(f"{k}.{f}")
        return bad

    pa, pb = a["paper"]["r57_anchor"]["conds"], b["paper"]["r57_anchor"]["conds"]
    bad = {cn: same(pa[cn], pb[cn]) for cn in pa}
    check("(Q) anchor conditions bit-identical to Run 57's code", all(not v for v in bad.values()) and set(pa) == set(pb), str(bad))
    ca, cb = a["r57"]["r57_clean_all"]["conds"]["clean"], b["r57"]["r57_clean_all"]["conds"]["clean"]
    check("(Q) the clean model on all pairs bit-identical", not same(ca, cb), str(same(ca, cb)))
    xa, xb = a["r57"]["r57_clean_all"]["r57"]["cuemask"], b["r57"]["r57_clean_all"]["r57"]["cuemask"]
    check("(Q) CUE / MASK bit-identical", all(eq(xa[s], xb[s]) for s in ("CUE", "MASKa", "MASKb")))
    A12, B12 = a["r57"]["r57_arms12"]["conds"], b["r57"]["r57_arms12"]["conds"]
    common = [c for c in A12 if c in B12 and not c.endswith("MEANP")]
    bad = {cn: same(A12[cn], B12[cn]) for cn in common}
    check(f"(Q) every reused arm on the first pairs bit-identical ({len(common)} conditions: {common})", all(not v for v in bad.values()) and len(common) >= 10, str(bad))
    check("(Q) end-of-call shuffle bit-identical", eq(a["r57"]["r57_arms12"].get("end_shuffle", {}).get("gen"), b["r57"]["r57_arms12"].get("end_shuffle", {}).get("gen")))
    rec = [c for c in A12 if c.endswith("W2BSmean")][0]
    band = rec.split("|")[0]
    w = A12[rec]
    plain, run = w["W2plain"], A12[f"{band}|L0mean"]["W2"]
    check("(Q) plain-edit last-position pass equals run_cond's W2 (target logit and the other answer's) bit for bit", plain["lt"] == run["lt"] and plain["ln"] == run["ln"]
          and plain["pred"] == run["pred"])
    z = A12[f"{band}|W2BSzero"]
    check("(Q) plain zero-target pass equals run_cond's L0zero W2", z["W2plain"]["lt"] == A12[f"{band}|L0zero"]["W2"]["lt"])
    ctrl = w["W2ctrl"]
    check("(Q) control pass equals run_cond's rand_raw W2 (same seeds)", ctrl["lt"] == A12[f"{band}|rand_raw"]["W2"]["lt"] and ctrl["ln"] == A12[f"{band}|rand_raw"]["W2"]["ln"])
    check("(Q) W2-BS: neither answer vector removed at the last position, list check passed, record and ranks present",
          all(A12[c]["W2BS"]["n_removed_t"] == 0 and A12[c]["W2BS"]["n_removed_n"] == 0 and A12[c]["W2BS"]["n_cells"] > 0 and A12[c]["W2BS"]["ex_check"]
              and None not in A12[c]["W2BS"]["rank_t"] for c in (rec, f"{band}|W2BSzero")))
    check("(Q) GPU / library record present", "gpu" in a["env"] and "tf32_matmul" in a["env"], str(a["env"]))


def partB(P):
    import torch

    import jsp.lm as JL
    from jsp.exps import common as C
    from jsp.lens import LensOps

    P.P57.install57("gemma27")
    P.P57.build_run57 = P._build57b
    P.P57.build_run57()
    P34 = P.P34
    OLD = P34.import_old(str(WS / P34.OLD_REL))
    g = torch.Generator().manual_seed(1)
    jac = {l: (torch.eye(64) + 0.5 * torch.randn(64, 64, generator=g) / 8).float() for l in range(62)}
    lens = types.SimpleNamespace(jacobians=jac, source_layers=sorted(jac))
    lm = JL.LM("/tmp/r47_tiny", device="cpu", dtype=torch.float32)
    ops = LensOps(lm, lens, cache_layers=40)
    prompts = ["Fact: The capital of the country where Synthetic Person01 was born is", "Fact: The capital of the country where Person X died is",
               "Fact: The capital of France is"]
    b = lm.encode(prompts)
    attn = b.attn.bool()
    cls = OLD._position_classes(attn)
    ex = C.clean_top_tokens(lm, b, 10)
    tg = torch.tensor([1000, 2000, 3000])
    fl = torch.tensor([1001, 2001, 3001])
    ex2, at_last = P.ex_last_two(ex, b.last, tg, fl)
    ok_list = all(set(ex2[r, t].tolist()) == set(ex[r, t].tolist()) | ({int(tg[r]), int(fl[r])} if bool(at_last[r, t]) else set())
                  for r in range(3) for t in range(ex.shape[1]))
    check("(B) widened list: the two answer tokens added at the last position only (set unchanged elsewhere)", ok_list and int(at_last.sum()) == 3)
    layers = list(range(24, 58))
    mu = torch.randn(64, 2, 3, 64, generator=g)
    fo = torch.tensor([0, 1, 0])
    for op in ("raw_mean", "raw_zero"):
        acts = {}
        for nm, e in (("plain", ex), ("bs", ex2)):
            eds = [(l, P34.make_edit34(ops, l, 10, attn, e, op, mu[l], cls, fo, seed=0, orth_against=OLD._orth_against)) for l in layers]
            T_ = b.ids.shape[1]
            cp = torch.arange(T_)[None, :].expand(3, T_)
            _, ro = lm.next_logits(b, edits=eds, capture=layers, capture_pos=cp)
            acts[nm] = ro.acts
        notlast = attn & ~at_last
        same = all(bool((acts["plain"][l][notlast] == acts["bs"][l][notlast]).all()) for l in layers)
        check(f"(B) {op}: activations at every position but the last bit-identical to the plain edit at every band layer ({len(layers)} layers)", same)
        print(f"    {op}: band layers where the last position differs: {sum(1 for l in layers if bool((acts['plain'][l][at_last] != acts['bs'][l][at_last]).any()))} "
              f"of {len(layers)} (the fake lens rarely ranks the two arbitrary tokens among its top ten, so equality there is possible)")
    # removal at the last position: a mock lens that always ranks the two answer tokens first
    import run57_cputest as T57

    hot = sorted(set(tg.tolist()) | set(fl.tolist()))
    mops = T57.MockOps(16, 4000, hot)
    exm = torch.stack([torch.randperm(3000, generator=g)[:10] + 900 for _ in range(3 * ex.shape[1])]).reshape(3, ex.shape[1], 10)
    exm2, _ = P.ex_last_two(exm, b.last, tg, fl)
    ex, ex2 = exm, exm2
    resid = torch.randn(3, ex.shape[1], 16, generator=g)
    recs_p, recs_b = {}, {}
    mu1 = torch.randn(2, 3, 16, generator=g)
    for e, rc in ((ex, recs_p), (ex2, recs_b)):
        fn = P34.make_edit34(mops, 5, 10, attn, e, "raw_mean", mu1, cls, fo, seed=0, orth_against=OLD._orth_against)
        P._rec_last(fn, 5, attn, e, b.last, tg, fl, mops, 10, rc)(resid)
    check("(B) record: with the answer tokens most active, the plain edit removes both at the last position and W2-BS neither",
          all(x == [1, 1, 1, 1] for x in recs_p[5]) and all(x == [1, 0, 1, 0] for x in recs_b[5]), f"{recs_p[5]} {recs_b[5]}")


def partW(rows_path):
    sys.path.insert(0, str(HERE))
    import run57_make_data as MD

    d = json.loads(Path(rows_path).read_text())
    rows = d["rows_all"]
    check(f"(W) all {len(rows)} rows of run57_rows_v1.json: both questions of every pair in one half", MD.same_half_ok(rows) and len(rows) == 2 * d["n_pairs_kept"])


# ------------------------------------------------------------------------------------------------ (D)
def synth(n, spec, rows_doc, mk="qwen27"):
    """a production result. spec: cname -> {"m": [(ma, mb)] CH2 margins, "mB": CHB, "m1": CH1, "mE": CH2SB, "w": [(wa, wb)], "r": [(ra, rb)],
    "mass": float, "bs_r": [(ra, rb)] for W2BS records}"""
    pairs = [p["pair_id"] for p in rows_doc["pairs"]][:n]
    rows = []
    for k in range(0, n, 2):
        blk = pairs[k : k + 2]
        rows += [p + "a" for p in blk] + [p + "b" for p in blk]
    P_ = {p["pair_id"]: p for p in rows_doc["pairs"]}
    pi = {p: k for k, p in enumerate(pairs)}
    items = [{"id": r, "target": 100 + j, "W2R_tok": 500 + j, "prompt": f"prompt {r}"} for j, r in enumerate(rows)]
    chk = {"items": {f"prompt {r}": {"tok": {"CHB": {mk: {"correct_ctx": [900 + j, "x"]}}}} for j, r in enumerate(rows)}}
    R = {"items": items, "ch_rows": {s: [[{"j": j} for j in range(len(rows))]] * 2 for s in ("CH2", "CH2SB", "CHB", "CH1")}, "conds": {},
         "w2_excl_last": [[100 + j, 500 + j] for j in range(len(rows))], "checks": {"letters": {"A": [1], "B": [2]}}, "errors": {}, "skipped": [],
         "prefix_check": {"clean": {"0": {"max_but_last": 0.0, "max_last": 0.0}}}}

    def qv(lst, r):
        return lst[pi[r[:-1]]]["ab".index(r[-1])]

    for cn, sp in spec.items():
        if "bs_r" in sp:
            continue
        c = {}
        if "w" in sp:
            c["W2"] = {"vals": [qv(sp["w"], r) for r in rows], "lt": [float(qv(sp["r"], r)) for r in rows], "ln": [0.0] * len(rows), "removed_old": 0.1}
            c["W2_8"] = {"gen_text": [(" " + P_[r[:-1]][r[-1]]["answer"]) if qv(sp["w"], r) else " Unknown" for r in rows]}
        for s, key in (("CH2", "m"), ("CH2SB", "mE"), ("CHB", "mB"), ("CH1", "m1")):
            M = sp.get(key, sp.get("m") if s != "CH1" else [(1.0, 1.0)] * n)
            mass = sp.get("mass", 0.9)
            c[s] = {"lA": [[qv(M, r) / 2, 0.0] for r in rows], "lB": [[0.0, qv(M, r) / 2] for r in rows], "pA": [[mass / 2] * 2 for _ in rows],
                    "pB": [[mass / 2] * 2 for _ in rows], "top": [[1, 2] for _ in rows]}
        R["conds"][cn] = c
    for cn, sp in spec.items():
        if "bs_r" in sp:
            band, a = cn.split("|")
            rec = {"w2bs": True}
            for src, rr_ in (("W2BS", sp["bs_r"]), ("W2plain", spec[f"{band}|{'L0mean' if a == 'W2BSmean' else 'L0zero'}"]["r"])):
                rec[src] = {"lt": [float(qv(rr_, r)) for r in rows], "ln": [0.0] * len(rows), "rank_t": [3] * len(rows), "rank_n": [5] * len(rows),
                            "rec": [None] * len(rows), "n_cells": 10, "n_removed_t": 0, "n_removed_n": 0, "ex_check": True}
            R["conds"][cn] = rec
    cm = {"pairs": pairs}
    for s in ("CUE", "MASKa", "MASKb"):
        vals = [((1.0 if k % 2 == 0 else -1.0) if s == "CUE" else (1.0 if k % 2 == 0 else -1.0) if s == "MASKa" else -1.0) for k in range(n)]
        cm[s] = {"lA": [[v / 2, 0.0] for v in vals], "lB": [[0.0, v / 2] for v in vals]}
    R["r57"] = {"checks": {"same_half": {"ok": True}, "streams_all_rows": {"one": True, "hop1": True}}, "cuemask": cm,
                "app_rec": {"HEAVY|L0meanBS": {"CH2": {"cells": 10, "any_removed": 0, "top": [0] * 4, "removed": [0] * 4}}}, "ex_check": {"CH2": {"ok": True}}}
    sha = "00b577cd7a5cf2f035811e4e3f97ae8b77bf190ab212ca773c5154533048d62d"
    return {"r57": {"r57_production": R}, "files_sha256": {"pairs": sha}, "env": {"gpu": "test"}, "wall_s": 1}, rows, chk, sha


def partD(rows_path):
    sys.path.insert(0, str(HERE))
    import run57b_analyze as A

    full = json.loads(Path(rows_path).read_text())
    rows_doc = {"pairs": full["pairs"][:60]}
    n = 60
    right = [(1.0, 1.0)] * n
    wr = [(1, 1)] * n
    now = [(0, 0)] * n
    cyc4 = [(1.0, 1.0), (1.0, -2.0), (-2.0, 1.0), (-1.0, -1.0)]
    base = {"clean": {"w": wr, "r": right, "m": right}, "HEAVY|rand_raw": {"w": wr, "r": right, "m": right}, "LATE-P|rand_raw": {"w": wr, "r": right, "m": right},
            "LATE-P|L0mean": {"w": wr, "r": right, "m": right}, "LATE-P|L0zero": {"w": wr, "r": right, "m": right}}
    cases = {
        "STILL": {"w": now, "r": right, "m": [(2.0, 1.0)] * n},                       # D = 1, pairs right
        "NO LONGER": {"w": now, "r": [cyc4[k % 4] for k in range(n)], "m": [cyc4[k % 4] for k in range(n)]},   # D = 0.25, mean Delta < 0
        "PARTLY": {"w": now, "r": right, "m": [((1.0, 1.0) if k % 10 < 6 else (-1.0, -0.5)) for k in range(n)]},  # D = 0.6
        "NOISE": {"w": now, "r": right, "m": [((10.0, 10.0) if k % 10 < 2 else (-0.5, -0.5)) for k in range(n)]},  # D = 0.2, mean Delta > 0
    }
    want1 = {"STILL": ("THE WORD STILL DECIDES", []), "NO LONGER": ("THE WORD NO LONGER DECIDES", []), "PARTLY": ("PARTLY", []), "NOISE": ("PARTLY", ["NOISE NOT EXCLUDED"])}
    want2 = {"STILL": "PAIRS STILL PICKED", "NO LONGER": "PAIRS NOT PICKED", "PARTLY": "PARTLY"}
    want3 = {"STILL": "AHEAD", "NO LONGER": "NOT AHEAD", "PARTLY": "AHEAD"}
    out = {}
    for lab, spec in cases.items():
        sp = dict(base)
        sp["HEAVY|L0mean"] = spec
        sp["HEAVY|L0meanBS"] = {k: v for k, v in spec.items() if k != "w"}
        sp["HEAVY|L0zero"] = cases["PARTLY"]
        sp["HEAVY|L0zeroBS"] = {k: v for k, v in cases["PARTLY"].items() if k != "w"}
        sp["HEAVY|MEANP"] = spec
        sp["HEAVY|W2BSmean"] = {"bs_r": spec["r"]}
        sp["HEAVY|W2BSzero"] = {"bs_r": [(1.0, -1.0) if k % 2 else (1.0, 1.0) for k in range(n)]}
        r, rows, chk, sha = synth(n, sp, rows_doc)
        rows_doc2 = dict(rows_doc, rows_all=rows)
        A.OUT.clear()
        summ, pi = {"models": {}}, {}
        A.analyse_model("qwen27", r, rows_doc2, sha, summ, pi, [], chk)
        out[lab] = summ["models"]["qwen27"]
    for lab, S in out.items():
        rr = S["readings"]["HEAVY|mean"]
        w1 = want1[lab]
        check(f"(D) Reading 1 {w1[0]} {w1[1]}", rr.get("r1") == w1[0] and all(x in (rr.get("r1_notes") or []) for x in w1[1]), f"{rr.get('r1')} {rr.get('r1_notes')}")
        if lab in want2:
            check(f"(D) Reading 2 {want2[lab]}", rr.get("r2") == want2[lab], str(rr.get("r2")))
        if lab in want3:
            check(f"(D) Reading 3 {want3[lab]} (under W2-BS)", rr.get("r3") == want3[lab] and rr.get("r3_w2bs") == want3[lab], f"{rr.get('r3')} {rr.get('r3_w2bs')}")
    rz = out["STILL"]["readings"]["HEAVY|zero"]
    check("(D) Reading 3 BETWEEN under the zero target (W2-BS r half right)", rz.get("r3") == "BETWEEN", str(rz.get("r3")))
    # unreadable: letter mass 0.1 under the arm
    sp = dict(base)
    sp["HEAVY|L0mean"] = dict(cases["STILL"], mass=0.1)
    sp["HEAVY|L0meanBS"] = {"m": cases["STILL"]["m"], "mass": 0.1}
    sp["HEAVY|L0zero"] = cases["STILL"]
    sp["HEAVY|W2BSmean"] = {"bs_r": right}
    r, rows, chk, sha = synth(n, sp, rows_doc)
    A.OUT.clear()
    summ = {"models": {}}
    A.analyse_model("qwen27", r, dict(rows_doc, rows_all=rows), sha, summ, {}, [], chk)
    rr = summ["models"]["qwen27"]["readings"]["HEAVY|mean"]
    check("(D) unreadable by choice (median letter mass 0.1 under the arm): no Reading 1 or 2 label; Reading 3 still read", rr.get("r1") == "UNREADABLE BY CHOICE"
          and rr.get("r2") == "UNREADABLE BY CHOICE" and rr.get("r3") == "AHEAD", f"{rr.get('r1')} {rr.get('r3')}")
    b = A.boot_stat(list(range(40)), {"Pa": [1] * 40, "Pc": [0] * 20 + [1] * 20, "Va": [1.0] * 40, "Vc": [1.0] * 40, "Gc": [0] * 20 + [1] * 20}, A.fn_d)
    check("(D) bootstrap: draws with the control's D at or below 0.52 set aside; more than 5% -> no interval", b[0] is None and b[2] > 500, str(b))
    src = (HERE / "run57b_analyze.py").read_text()
    sm = src[src.index("def smoke_main"):src.index("# ------------------------------------------------------------------------------------------------ production")]
    check("(D) the smoke analysis computes no score under an arm (no per_pair / scores call; arm records read only for removal counts)",
          "per_pair(" not in sm and "scores(" not in sm)


def main():
    part = _opt("--part", "0")
    if part == "Q":
        partQ(_opt("--res", "/tmp/r57bcpu_t/smoke.json"), _opt("--ref", "/tmp/r57cpu_t/smoke.json"))
    elif part == "W":
        partW(_opt("--rows", str(HERE / "data" / "run57_rows_v1.json")))
    elif part == "D":
        partD(_opt("--rows", str(HERE / "data" / "run57_rows_v1.json")))
    else:
        P = load()
        if part == "0":
            part0(P)
        elif part == "B":
            partB(P)
    print("\nALL PASS" if not fails else f"\n{len(fails)} FAILED: {fails}")


if __name__ == "__main__":
    main()
