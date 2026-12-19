"""CPU test of Run 53 (run53_probe.py, run53_analyze.py, run53_foilprep.py). No GPU, no Modal, nothing is spawned.

  (0) structure: the patched _run34 = Run 52's patched _run34 plus the listed insertion only (no line lost); bands, RAND-DM and BRIDGE-OUT bands
      as pre-registered; condition counts (Qwen 38, Gemma 32; smoke 10 each); seed codes distinct over the streams; make_edit53 on toy tensors:
      raw_zero / raw_mean / rand_raw bitwise equal to make_edit34b, noise m = m x rand_raw's delta (same directions), bout_mean bitwise equal to
      Run 34d's make_edit34d ownb_mean; R2._basis_edit is lesion_formats' function object.
  (1) real tokenizers (Qwen3.6-27B, Gemma-3-27B-it local copies): " A" and " B" single tokens; the checked foil file equals a recomputation of
      run53_probe.foil_table; every CH2 prompt's prefix tokens = the tokens of the written prompt (encode(fed)), and how often tokenizing the
      whole choice text as one string would differ at the join (reported).
  (2) analysis: label rules at their thresholds; bootstrap against a plain loop; an end-to-end synthetic results file per model with planted
      outcomes (PICKED / LOST / PARTLY, AHEAD, RAND-DM matching, BRIDGE-OUT), the mechanical checks (a planted reproduction difference, a prefix
      difference, too few kept items are MECHANICAL FAILURE).
  (3) _run53 on a tiny random Qwen3.6-architecture model (fake lens, smoke stage, test_keep_all): no errors; W2 and W1 equal an unpatched
      Run 52 (_run52) item by item and in removed norm (L0 arms, two bands); W2-8 equals Run 52b's eight-token loop (_run52b) token by token;
      BRIDGE-OUT W2 / W1 equal Run 34d's OWNB mean (_run34d) item by item; choice rows built, prefix tokens equal, prefix check logged;
      full_clean ran.
  (4) the same on a tiny random Gemma-3 model (without Run 34d).
usage: OMP_NUM_THREADS=4 PYTHONPATH=<ws>/references/jspace-preference-v1/src:<ws>/references/jspace-preference-v1/external/jacobian-lens \
       $HOME/tvenv11/bin/python experiments/lw600/run53_cputest.py --part 0|1|2|3|4 [--sub run|r52|r52b|r34d] [--n 6]
"""
from __future__ import annotations

import contextlib
import copy
import difflib
import inspect
import io
import json
import sys
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
WS = HERE.parents[1]
SRC = WS / "references" / "jspace-preference-v1" / "src"
RES = WS / "results" / "lw600"
fails: list = []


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


def load_probe():
    sys.path[:0] = [str(HERE), str(SRC)]
    sys.modules["modal"] = None
    import run53_probe as P

    sys.modules.pop("modal", None)
    return P


def toks_real():
    import transformers
    from huggingface_hub import snapshot_download

    out = {}
    for mk, rid in (("qwen27", "Qwen/Qwen3.6-27B"), ("gemma27", "unsloth/gemma-3-27b-it")):
        p = snapshot_download(rid, allow_patterns=["tokenizer*", "special_tokens_map.json", "*.model", "vocab*", "merges*"], local_files_only=True)
        out[mk] = transformers.AutoTokenizer.from_pretrained(p)
    return out


# ================================================================================================ (0)
def part0(P):
    import torch

    P34 = P.P34
    o = textwrap_dedent(P.P52.patched_source()).splitlines()
    n = P.patched_source().splitlines()
    sm = difflib.SequenceMatcher(a=o, b=n, autojunk=False)
    bad = []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag in ("equal", "insert"):
            continue
        if tag == "replace":
            for ln in o[i1:i2]:
                if not any(x == ln or x == ln.replace("_r52(", "_r53(") for x in n[j1:j2]):
                    bad.append(ln)
        else:
            bad.extend(o[i1:i2])
    check("(0) the patched _run34 = Run 52's plus the insertion (no line lost)", not bad, f"{bad[:3]}")
    check("(0) the insertion returns to _R53_MAIN right before Run 34's condition loop",
          '    return _R53_MAIN(dict(locals()))' in P.patched_source() and P.patched_source().index("_R53_MAIN") < P.patched_source().index('order = cfg.get("conds")'))
    P.install("qwen27")
    want = {"EARLY-O": (24, 39), "MID": (40, 47), "EM": (24, 47), "LATE-P": (48, 59), "HEAVY": (28, 59), "FULL": (24, 59)}
    check("(0) Qwen bands as pre-registered", P.BANDS53["qwen27"] == want and all(P34.BANDS[b] == list(range(lo, hi + 1)) for b, (lo, hi) in want.items()))
    check("(0) Gemma bands as pre-registered", P.BANDS53["gemma27"] == {"EARLY": (24, 38), "LATE-W": (39, 57), "LATE-P": (47, 57), "FULL": (24, 57)})
    check("(0) RAND-DM bands Qwen 48-59, 28-59; Gemma 24-38, 39-57", P.RANDDM_BANDS == {"qwen27": ("LATE-P", "HEAVY"), "gemma27": ("EARLY", "LATE-W")})
    check("(0) BRIDGE-OUT bands Qwen 24-39, 40-59, 24-59; Gemma 24-38, 39-57, 24-57", P.BOUT_RANGES == {"qwen27": {"EARLY-O": (24, 39), "LATE-W": (40, 59), "FULL": (24, 59)},
                                                                                                   "gemma27": {"EARLY": (24, 38), "LATE-W": (39, 57), "FULL": (24, 57)}}
          and P34.BANDS["LATE-W"] == list(range(40, 60)))
    oq, og = P.run_order53("qwen27"), P.run_order53("gemma27")
    check("(0) conditions: Qwen 1 + 18 + 3 + 16 = 38, Gemma 1 + 12 + 3 + 16 = 32; smoke 10 each", len(oq) == 38 == len(set(oq)) and len(og) == 32 == len(set(og))
          and len(P.run_order53("qwen27", True)) == 10 and len(P.run_order53("gemma27", True)) == 10, f"{len(oq)} {len(og)}")
    sids = [P34.STREAM_ID["two"], P34.STREAM_ID["one"]] + [v[2] for v in P.CH_STREAMS.values()]
    codes = [s * 10 + c for s in sids for c in set(P34.BAND_CODE[b] for b in list(want) + ["LATE-W"])]
    check("(0) seed codes distinct over W2, W1 and the four choice streams (Qwen band codes)", len(codes) == len(set(codes)) and P34.STREAM_ID["two"] == 1 and P34.STREAM_ID["one"] == 3)
    check("(0) L0 arms use Run 34b's edit (Run 52's)", P34.make_edit34 is P.P34B.make_edit34b)
    # make_edit53 on toy tensors
    g = torch.Generator().manual_seed(0)
    Dd, V, B, T = 16, 50, 3, 7

    class Ops:
        valid = torch.ones(V, dtype=torch.bool)
        Wm = torch.randn(V, Dd, generator=g)

        def readout(self, h, layer):
            return h @ self.Wm.T

        def atoms(self, layer, ids):
            ids = torch.as_tensor(ids).reshape(-1)
            a = self.Wm[ids]
            return a / a.norm(dim=-1, keepdim=True)

    ops = Ops()
    resid = torch.randn(B, T, Dd, generator=g)
    mask = torch.ones(B, T, dtype=torch.bool)
    mask[2, 5:] = False
    ex = torch.randint(0, V, (B, T, 10), generator=g)
    mu = torch.randn(2, 3, Dd, generator=g)
    cls = P34.import_old(str(WS / P34.OLD_REL))._position_classes(mask)
    fo = torch.tensor([0, 1, 0])
    OLD = P34.import_old(str(WS / P34.OLD_REL))
    eq = True
    for op in ("raw_zero", "raw_mean", "rand_raw"):
        s1, s2 = {"old": {}, "sum": {}, "cnt": {}}, {"old": {}, "sum": {}, "cnt": {}}
        a = P.P34B.make_edit34b(ops, 30, 10, mask, ex, op, mu, cls, fo, seed=77, stats=s1, orth_against=OLD._orth_against)(resid.clone())
        b = P.make_edit53(ops, 30, 10, mask, ex, op, mu, cls, fo, seed=77, stats=s2)(resid.clone())
        eq = eq and torch.equal(a, b) and s1["old"] == s2["old"]
    check("(0) make_edit53 = make_edit34b bitwise for raw_zero, raw_mean, rand_raw (and the same removed-norm log)", eq)
    base = P.make_edit53(ops, 30, 10, mask, ex, "rand_raw", mu, cls, fo, seed=77)(resid.clone())
    ok = True
    for m in (2, 4, 8, 16):
        x = P.make_edit53(ops, 30, 10, mask, ex, "rand_raw", mu, cls, fo, seed=77, scale=float(m))(resid.clone())
        ok = ok and torch.allclose(resid - x, m * (resid - base), atol=1e-5)
    check("(0) noise m: m times rand_raw's delta, same random directions", ok)
    import run34d_probe as P34D

    E = torch.zeros(B, 4, Dd)
    E[0, :2] = ops.atoms(30, [3, 9])
    E[1, :1] = ops.atoms(30, [5])
    has = torch.tensor([True, True, False])
    a = P34D.make_edit34d(ops, 30, 10, mask, ex, "ownb_mean", mu, cls, fo, spare=(E, has))(resid.clone())
    b = P.make_edit53(ops, 30, 10, mask, ex, "bout_mean", mu, cls, fo, spare=(E, has))(resid.clone())
    check("(0) bout_mean = Run 34d's make_edit34d ownb_mean bitwise; rows without forms untouched", torch.equal(a, b) and torch.equal(b[2], resid[2]))
    import importlib

    R2ref = P.R2
    check("(0) RAND-DM removal is lesion_formats' _basis_edit / _rotation", R2ref._basis_edit.__module__ == "lesion_formats_imp53" and
          inspect.getsource(R2ref._basis_edit) == inspect.getsource(importlib.import_module("lesion_formats")._basis_edit))
    try:
        P.install("gemma27")
        ok = False
    except RuntimeError:
        ok = True
    check("(0) a second model in the same process is refused", ok)


def textwrap_dedent(s):
    import textwrap

    return textwrap.dedent(s)


# ================================================================================================ (1)
def part1(P):
    toks = toks_real()
    for mk, tk in toks.items():
        a, b = tk(" A", add_special_tokens=False).input_ids, tk(" B", add_special_tokens=False).input_ids
        check(f"(1) {mk}: ' A' and ' B' single tokens", len(a) == 1 and len(b) == 1, f"{a} {b}")
    D = SRC / "jsp" / "data"
    fd = json.loads((HERE / "data" / "run53_foils_v1.json").read_text())
    foils = fd["items"] if isinstance(fd, dict) else fd
    cpath = Path(_opt("--checked", str(HERE / "data" / "run53_foils_checked_v1.json")))
    tab = P.foil_table(toks, json.loads((D / "lens-eval-multihop.json").read_text())["items"], json.loads((D / "probe-swap.json").read_text())["items"],
                       json.loads((HERE / "data" / "run22_items_v1.json").read_text())["items"], foils, json.loads((HERE / "data" / "run52b_forms_v2.json").read_text())["items"])
    if cpath.exists():
        ck = json.loads(cpath.read_text())
        check("(1) the checked foil file equals a recomputation of foil_table", ck["items"] == json.loads(json.dumps(tab["items"])) and ck["summary"] == tab["summary"])
    print("   ", json.dumps(tab["summary"]))
    OLD = P.P34.import_old(str(WS / P.P34.OLD_REL))
    for mk, tk in toks.items():
        lm = types.SimpleNamespace(tok=tk)
        n, join_diff, pre_bad, ex = 0, 0, 0, None
        for p, e in tab["items"].items():
            if not e.get("use", {}).get("CH2"):
                continue
            fed, tid = OLD._cloze_fixed(lm, p, e["answer"])
            bos = getattr(tk, "bos_token", None)
            text = (bos if bos and not fed.startswith(bos) else "") + fed
            pre = tk(text, add_special_tokens=False).input_ids
            app = tk(P.APP_TEXT.format(a=e["answer_opt"], b=e["near"]), add_special_tokens=False).input_ids
            ids = pre + app
            whole = tk(text + P.APP_TEXT.format(a=e["answer_opt"], b=e["near"]), add_special_tokens=False).input_ids
            n += 1
            pre_bad += ids[: len(pre)] != pre
            if whole != ids:
                join_diff += 1
                ex = ex or (tk.decode(ids[len(pre) - 2 : len(pre) + 3]), [tk.decode([t]) for t in ids[len(pre) - 1 : len(pre) + 2]], [tk.decode([t]) for t in whole[len(pre) - 1 : len(pre) + 2]])
        check(f"(1) {mk}: the prefix tokens of every CH2 prompt ({n}) equal the tokens of the written prompt", pre_bad == 0 and n > 0)
        print(f"    {mk}: tokenizing the whole choice text as one string would differ at the join for {join_diff} of {n} (example {ex}); the probe joins token lists")


# ================================================================================================ (2) analysis
def syn_result(mk, n=60, bands_plan=None, flip_ref=False, prefix_bad=False, n_kept=None, path="/tmp/r53_cpu/syn"):
    """a synthetic run file. Every item: answer 'ans{j}', W2 row i = j. bands_plan[band][arm] = dict(said=set, first=set, ch=set, w2r=set, ch1=set, chb=set,
    sb=set). Control (rand_raw) and clean: everything right unless given."""
    import run53_analyze as AN

    M = AN.MODELS[mk]
    Pth = Path(path)
    Pth.mkdir(parents=True, exist_ok=True)
    allb = list(dict.fromkeys(M["bands"] + M["bout"]))
    full = set(range(n))
    nk = n if n_kept is None else n_kept
    items = [{"id": f"it{j}", "answer": f"ans{j}", "target": 1000 + j} for j in range(n)]
    meta = [{"j": j, "id": f"it{j}", "prompt": f"Fact: prompt {j} is", "target": 1000 + j, "W2R_tok": 2000 + j, "W2RSB_tok": 3000 + j,
             "use": {"CH2": True, "W2R": True, "CH2SB": True, "W2RSB": True, "CH1": True, "CHB": True}} for j in range(n)]
    forms = {f"Fact: prompt {j} is": {"two_accept": [f"ans{j}"], "loader_id": f"it{j}"} for j in range(n)}
    ch_rows = {s: [[{"i": j, "j": j} for j in range(n)] for _ in (0, 1)] for s in ("CH2", "CH2SB", "CH1", "CHB")}

    def cond(band, arm, plan):
        said, first, ch = plan.get("said", full), plan.get("first", full), plan.get("ch", full)
        w2r, sb, ch1, chb = plan.get("w2r", full), plan.get("sb", full), plan.get("ch1", full), plan.get("chb", full)
        clean_bad = plan.get("clean_bad", set())

        def chrec(right):
            lA = [[2.0, 0.0] if j in right else [0.0, 2.0] for j in range(n)]
            lB = [[0.0, 2.0] if j in right else [2.0, 0.0] for j in range(n)]
            return {"lA": lA, "lB": lB, "pA": [[0.4, 0.4]] * n, "pB": [[0.4, 0.4]] * n, "removed_old": 0.05}
        rec = {"band": band, "arm": arm,
               "W2": {"vals": [int(j in first) for j in range(n)], "acc": len(first) / n, "removed_old": 0.05, "secs": 1.0, "gen_secs": 0.5,
                      "lt": [1.0] * n, "ln": [0.0 if j in w2r else 2.0 for j in range(n)], "ls": [0.0] * n},
               "W2_8": {"gen_text": [f" the ans{j} x" if (j in said and j not in clean_bad) else " the other" for j in range(n)]},
               "W1": {"vals": [1] * n, "acc": 1.0}, "CH2": chrec(ch - clean_bad), "CH2SB": chrec(sb), "CH1": chrec(ch1), "CHB": chrec(chb), "secs": 2.0}
        return rec
    conds = {"clean": cond(None, None, {"clean_bad": set(range(nk, n))})}
    for b in allb:
        for arm in ("L0mean", "L0zero", "rand_raw", "BOUT") + tuple(f"noise{m}" for m in AN.NOISE) + tuple(f"basis{k}" for k in AN.BASIS_K):
            conds[f"{b}|{arm}"] = cond(b, arm, (bands_plan or {}).get(b, {}).get(arm, {}))
    pc = {"clean": {"24": {"max_but_last": 0.0, "max_last": 0.0}}, f"{allb[0]}|L0mean": {"24": {"max_but_last": 0.0, "max_last": 0.5}},
          f"{allb[0]}|L0zero": {"24": {"max_but_last": 0.0, "max_last": 2e-3 if prefix_bad else 0.0}}}
    R = {"conds": conds, "items": meta, "ch_rows": ch_rows, "w2_excl_last": [[1000 + j, 2000 + j] if j < 25 else [] for j in range(n)], "prefix_check": pc,
         "checks": {"letters": {"single": True}, "ch_prefix_tokens_equal": True, "foil_tok_recheck": {"n_mismatch": 0}}, "skipped": [], "errors": {}}
    rng = {b: [int(x) for x in (AN.BAND_RANGE.get(b) or "24-30").split("-")] for b in allb}
    r = {"stage": "run", "wall_s": 1, "errors": {}, "r53": R, "items": items, "bands": {b: list(range(lo, hi + 1)) for b, (lo, hi) in rng.items()},
         "streams": {"two": {"n": n, "row_item": list(range(n)), "tgt": list(range(n)), "clean_ok": [1] * n}, "one": {"n": n, "row_item": list(range(n)), "tgt": list(range(n)), "clean_ok": [1] * n}}}
    ref = {"streams": copy.deepcopy(r["streams"]), "conds": {}}
    for b in allb:
        for arm, k in AN.ARM52.items():
            ref["conds"][f"two|{b}|{k}"] = {"vals": list(conds[f"{b}|{arm}"]["W2"]["vals"])}
            ref["conds"][f"one|{b}|{k}"] = {"vals": list(conds[f"{b}|{arm}"]["W1"]["vals"])}
    if flip_ref:
        k0 = sorted(ref["conds"])[0]
        ref["conds"][k0]["vals"][0] = 1 - ref["conds"][k0]["vals"][0]
    return r, ref, forms


def run_an(mk, r, ref, forms):
    import run53_analyze as AN

    AN.OUT.clear()
    with contextlib.redirect_stdout(io.StringIO()):
        r34 = {"conds": {f"{st}|{b34}|OWNB|mean": {"vals": list(r["r53"]["conds"][f"{b}|BOUT"][s]["vals"]), "acc": 1.0}
                         for b, b34 in AN.R34D.items() for s, st in (("W2", "two"), ("W1", "one"))}} if mk == "qwen27" else None
        out = AN.analyse_model(mk, r, forms, ref, r34, None, False, {})
    return "\n".join(AN.OUT), out


def part2():
    sys.path[:0] = [str(HERE)]
    import numpy as np

    import run53_analyze as AN

    L1 = AN.label_r1
    check("(2) Reading 1 band thresholds", L1(0.85, 0.75, (0.2501, 1)) == "PICKED WHERE IT CANNOT BE WRITTEN" and L1(0.8499, 0.75, (0.3, 1)) == "PARTLY"
          and L1(0.9, 0.7499, (0.3, 1)) == "PARTLY" and L1(0.9, 0.8, (0.25, 1)) == "PARTLY" and L1(0.5, 0.25, (-0.1, 0.7499)) == "LOST EITHER WAY"
          and L1(0.5, 0.25, (-0.1, 0.75)) == "PARTLY" and L1(0.5, 0.2501, (-0.1, 0.5)) == "PARTLY" and L1(None, None, None) == "NOT AVAILABLE")
    M = AN.label_r1_model
    P_, L_ = "PICKED WHERE IT CANNOT BE WRITTEN", "LOST EITHER WAY"
    check("(2) Reading 1 per model", M([(P_, 1, 1), (P_, None, None)]) == "THE WORD, NOT THE STEP" and M([(L_, 0.75, 0.75), (P_, 1, 1)]) == "THE STEP"
          and M([(L_, 0.74, 0.9)]) == "LOST WITH THE HOPS" and M([(L_, 0.9, 0.9), (L_, 0.1, 0.9)]) == "THE STEP" and M([(L_, None, 0.9)]) == "MIXED"
          and M([(P_, 1, 1), ("PARTLY", 1, 1)]) == "MIXED" and M([]) == "NOT APPLICABLE")
    R2_ = AN.label_r2
    check("(2) Reading 2 band", R2_(0.75, None, 5) == "AHEAD AT THE ANSWER POSITION" and R2_(0.75, 0.74, 20).startswith("BETWEEN") and R2_(0.75, 0.75, 20) == "AHEAD AT THE ANSWER POSITION"
          and R2_(0.25, None, 0) == "NOT AHEAD" and R2_(0.2501, None, 0) == "BETWEEN" and R2_(0.7499, None, 0) == "BETWEEN")
    A_ = "AHEAD AT THE ANSWER POSITION"
    check("(2) Reading 2 model", AN.label_r2_model([A_, "BETWEEN"], 25) == "AHEAD" and AN.label_r2_model([A_, "BETWEEN"], 5) == "AHEAD (UNEQUAL PROTECTION NOT EXCLUDED)"
          and AN.label_r2_model([A_, "BETWEEN", "BETWEEN"], 25) == "NEITHER" and AN.label_r2_model(["NOT AHEAD", A_], 25) == "AHEAD and NOT AHEAD")
    check("(2) Reading 3", AN.label_r3_kind(0.9, 0.7, (0.01, 0.3)) == "SPECIFIC TO THE OPERATOR" and AN.label_r3_kind(0.9, 0.7001, (0.01, 0.3)) == "UNCLEAR"
          and AN.label_r3_kind(0.9, 0.6, (0.0, 0.3)) == "UNCLEAR" and AN.label_r3_kind(0.9, 0.8, (-0.1, 0.3)) == "NOT SPECIFIC"
          and AN.label_r3_band({"noise": "SPECIFIC TO THE OPERATOR", "removal": "SPECIFIC TO THE OPERATOR"}) == "SPECIFIC"
          and AN.label_r3_band({"noise": "SPECIFIC TO THE OPERATOR", "removal": "NO MATCHED CONTROL"}) == "UNCLEAR"
          and AN.label_r3_band({"noise": "NOT SPECIFIC", "removal": "SPECIFIC TO THE OPERATOR"}) == "NOT SPECIFIC")
    check("(2) dose matching within 0.15, tie to the smaller dose", AN.match_dose(0.5, {"a": 0.65, "b": 0.35, "c": 0.9})[0] == "a"
          and AN.match_dose(0.5, {"a": 0.66, "b": 0.34})[0] is None and AN.match_dose(0.5, {"a": 0.66, "b": 0.34})[1] == ["a", "b"])
    check("(2) Reading 4", AN.label_r4([(0.9, 0.85), (0.85, 0.9)]) == "NOT NEEDED FOR THE CHOICE" and AN.label_r4([(0.5, 0.9)]) == "NEEDED"
          and AN.label_r4([(0.7, 0.9)]).startswith("IN WORDS"))
    check("(2) damage 0.70 / SLIGHT 0.85", AN.damage_of(0.70) == "DAMAGE" and AN.damage_of(0.7001) == "SLIGHT" and AN.damage_of(0.85) == "SLIGHT" and AN.damage_of(0.8501) == "none")
    check("(2) SAID8 whole word, case and accents folded", AN.said8(" the Sao Paulo, ", ["São Paulo"]) == 1 and AN.said8(" Atlanticism", ["atlantic"]) == 0
          and AN.said8(" ATLANTIC.", ["atlantic"]) == 1 and AN.said8(" 15 or", ["5"]) == 0 and AN.said8(" is 5.", ["5"]) == 1)
    check("(2) m score: order 0 A correct, order 1 B correct; strict", AN.m_score([2, 0], [0, 1]) == 3 and AN.m_score([0, 2], [1, 0]) == -3 and AN.strict([2, 0], [0, 1]) == 1 and AN.strict([2, 1], [0, 0]) == 0)
    sa = [1] * 30 + [0] * 30
    sc = [1] * 60
    ca = [1] * 50 + [0] * 10
    cc = [1] * 60
    bs = AN.boot_gr(sa, sc, ca, cc)
    rng = np.random.default_rng(AN.SEED)
    idx = rng.integers(0, 60, size=(AN.NBOOT, 60))
    vals = []
    for row in idx[:300]:
        p2 = np.mean([sa[i] for i in row]) / np.mean([sc[i] for i in row])
        c2 = (np.mean([ca[i] for i in row]) - 0.5) / (np.mean([cc[i] for i in row]) - 0.5)
        vals.append((c2 - p2) / (1 - p2))
    X = np.array([sa, sc, ca, cc], dtype=float)[:, idx[:300]].mean(-1)
    vec = ((X[2] - 0.5) / (X[3] - 0.5) - X[0] / X[1]) / (1 - X[0] / X[1])
    check("(2) vectorised bootstrap = plain loop on the same resamples; point R inside its interval", np.allclose(vec, vals) and bs["R"][0] <= (2 * 50 / 60 - 1 - 0.5) / 0.5 <= bs["R"][1], str(bs))
    # ---- end to end, Qwen: planted bands
    n = 60
    F = set(range(n))
    half = set(range(30))
    plan = {"EARLY-O": {"L0mean": {"said": half, "ch": F, "w2r": F}, "L0zero": {"said": set(range(57)), "ch": F}},              # p2 .5, c2 1, R 1 -> PICKED; AHEAD
            "MID": {"L0mean": {"said": half, "ch": set(range(33)), "ch1": F, "chb": F, "w2r": set(range(9))}},                 # c2 .1 R -.8 -> LOST (hops fine) ; NOT AHEAD
            "EM": {"L0mean": {"said": set(range(45)), "ch": F}},                                                              # p2 .75 SLIGHT
            "LATE-P": {"L0mean": {"said": half, "ch": F}, "noise2": {"said": set(range(33)), "ch": set(range(45))},          # matched noise2 (p2 .55) c2 .5 -> SPECIFIC
                       "basis8": {"said": set(range(28)), "ch": set(range(42))}},                                             # basis8 p2 .467 c2 .4 -> SPECIFIC
            "HEAVY": {"L0mean": {"said": half, "ch": F}, "noise2": {"said": set(range(31)), "ch": F}},                         # noise2 c2 1 -> NOT SPECIFIC
            "FULL": {"BOUT": {"said": half, "ch": set(range(45)), "chb": F}}}                                                  # c2 .5 -> NEEDED
    for b in ("HEAVY",):
        for k in (8, 16, 32, 64):
            plan[b][f"basis{k}"] = {"said": F, "ch": F}
    for k in (16, 32, 64):
        plan["LATE-P"][f"basis{k}"] = {"said": F, "ch": F}
    for m in (4, 8, 16):
        plan["LATE-P"][f"noise{m}"] = {"said": F, "ch": F}
        plan["HEAVY"][f"noise{m}"] = {"said": F, "ch": F}
    r, ref, forms = syn_result("qwen27", n, plan)
    txt, out = run_an("qwen27", r, ref, forms)
    check("(2) synthetic Qwen: mechanical checks pass, 60 kept", "MECHANICAL CHECKS PASS" in txt and "KEPT ITEMS 60" in txt, txt[-1500:] if "MECHANICAL CHECKS PASS" not in txt else "")
    check("(2) synthetic: EARLY-O PICKED, MID LOST EITHER WAY, EM SLIGHT", out["bands"]["EARLY-O"]["mean"]["label_r1"] == "PICKED WHERE IT CANNOT BE WRITTEN"
          and out["bands"]["MID"]["mean"]["label_r1"] == "LOST EITHER WAY" and out["bands"]["EM"]["mean"]["damage"] == "SLIGHT", str({b: out["bands"][b]["mean"].get("label_r1") for b in out["bands"]}))
    check("(2) synthetic: model label THE STEP (MID lost, both hops picked)", out["labels"]["mean"]["r1"] == "THE STEP", out["labels"]["mean"]["r1"])
    check("(2) synthetic: zero target, no band with damage -> NOT APPLICABLE", out["labels"]["zero"]["r1"] == "NOT APPLICABLE", out["labels"]["zero"]["r1"])
    check("(2) synthetic: Reading 2 EARLY-O AHEAD, MID NOT AHEAD (w2r (0.15-0.5)/0.5 = -0.7)", out["bands"]["EARLY-O"]["mean"]["label_r2"] == "AHEAD AT THE ANSWER POSITION"
          and out["bands"]["MID"]["mean"]["label_r2"] == "NOT AHEAD")
    check("(2) synthetic: Reading 3 LATE-P SPECIFIC (noise2 and basis8 matched), HEAVY NOT SPECIFIC", out["r3"]["LATE-P"]["label"] == "SPECIFIC" and out["r3"]["HEAVY"]["label"] == "NOT SPECIFIC",
          str(out["r3"]))
    check("(2) synthetic: Reading 4 NEEDED (FULL c2 0.5)", out["r4"] == "NEEDED", out["r4"])
    r, ref, forms = syn_result("qwen27", n, plan, flip_ref=True)
    txt, out = run_an("qwen27", r, ref, forms)
    check("(2) synthetic: a reproduction difference -> MECHANICAL FAILURE, no readings", "MECHANICAL FAILURE" in txt and "LABEL READING 1" not in txt)
    r, ref, forms = syn_result("qwen27", n, plan, prefix_bad=True)
    txt, out = run_an("qwen27", r, ref, forms)
    check("(2) synthetic: a prefix difference of 2e-3 under the zero target -> MECHANICAL FAILURE (0.5 at the last position under the mean target is not)",
          "MECHANICAL FAILURE" in txt and "prefix activations" in txt and "EARLY-O|L0mean   L24: all-but-last 0, last 0.5  -> ok" in txt, txt[txt.find("Prefix"):txt.find("Prefix") + 600])
    r, ref, forms = syn_result("qwen27", n, plan, n_kept=39)
    txt, out = run_an("qwen27", r, ref, forms)
    check("(2) synthetic: 39 kept items -> MECHANICAL FAILURE", "MECHANICAL FAILURE" in txt and "at least 40 kept items" in txt)
    # Gemma: early band
    gplan = {"EARLY": {"L0mean": {"said": half, "ch": set(range(54)), "ch1": F, "chb": F}}}  # p2 .5, c2 .8, R .6 -> PARTLY
    r, ref, forms = syn_result("gemma27", n, gplan)
    txt, out = run_an("gemma27", r, ref, forms)
    check("(2) synthetic Gemma: tolerance reproduction passes; early band reported alone (PARTLY)", "MECHANICAL CHECKS PASS" in txt and "Gemma early band (24-38) alone, mean target: PARTLY" in txt)


# ================================================================================================ (3) / (4) tiny models
def part_tiny(P, mk: str, sub: str):
    """sub run: _run53 on the tiny model, saved; sub r52 / r52b / r34d: the reference harness on the same items, compared with the saved run"""
    import torch

    import jsp.lm as JL

    P34 = P.P34
    OLD = P34.import_old(str(WS / P34.OLD_REL))
    orig_lm = JL.LM
    JL.LM = lambda model_id, *a, **k: orig_lm(model_id, device="cpu", dtype=torch.float32)
    Dd = 64
    g = torch.Generator().manual_seed(1)
    nl = 63 if mk == "qwen27" else 62
    jac = {l: (torch.eye(Dd) + 0.5 * torch.randn(Dd, Dd, generator=g) / Dd**0.5).float() for l in range(nl)}
    fake = types.SimpleNamespace(jacobians=jac, source_layers=sorted(jac))
    tiny = "/tmp/r20_tiny" if mk == "qwen27" else "/tmp/r47_tiny"

    def patch_old(O):
        O._load_lens = lambda *a, **k: (fake, "fake-lens")
        O.MODELS[mk] = dict(O.MODELS[mk], model_id=tiny)

    patch_old(OLD)
    import transformers

    tk = transformers.AutoTokenizer.from_pretrained(tiny)
    out = Path(f"/tmp/r53_cpu_{mk}")
    out.mkdir(parents=True, exist_ok=True)
    D = SRC / "jsp" / "data"
    paths = {"mh": str(D / "lens-eval-multihop.json"), "ps": str(D / "probe-swap.json"), "items22": str(WS / P34.ITEMS22_REL), "results": str(out / "vol"),
             "old_res": str(WS / P34.OLD_RES_REL)}
    nn = int(_opt("--n", "6"))
    band_a, band_b = ("MID", "EARLY-O") if mk == "qwen27" else ("LATE-W", "EARLY")
    conds53 = ["clean"] + [f"{band_a}|{a}" for a in ("L0mean", "L0zero", "rand_raw", "noise2", "basis8")] + [f"{band_b}|{a}" for a in ("L0mean", "BOUT")]
    cfg = {"tag": "_cpu53", "t_max": 1e9, "t_hard": 1e9, "test_keep_all": True, "paths": paths, "old_path": str(WS / P34.OLD_REL), "smoke_n": nn,
           "paths53": {"foils": str(out / "foils.json"), "checked": str(out / "checked.json")}, "conds53": conds53}
    saved = out / "r53_run.json"
    if sub == "run":
        fd = json.loads((HERE / "data" / "run53_foils_v1.json").read_text())
        foils = fd["items"] if isinstance(fd, dict) else fd
        tab = P.foil_table({"qwen27": tk, "gemma27": tk}, json.loads((D / "lens-eval-multihop.json").read_text())["items"], json.loads((D / "probe-swap.json").read_text())["items"],
                           json.loads((HERE / "data" / "run22_items_v1.json").read_text())["items"], foils, json.loads((HERE / "data" / "run52b_forms_v2.json").read_text())["items"])
        (out / "checked.json").write_text(json.dumps(dict(tab, foils_sha256="test")))
        (out / "foils.json").write_text(json.dumps(fd))
        r = P._run53(mk, "smoke", cfg, _Vol(), _Vol())
        saved.write_text(json.dumps(r))
        R = r["r53"]
        for ln in r["log"][-12:]:
            print("   ", ln[:260])
        check(f"(3/4) {mk} tiny: _run53 no errors, done, nothing skipped, {len(conds53)} conditions", not R["errors"] and not r["errors"] and r.get("done") and not R["skipped"]
              and list(R["conds"]) == conds53, str(list(R["errors"].items())[:1])[:2500])
        nch = {s: len(R["ch_rows"][s][0]) for s in R["ch_rows"]}
        check(f"(3/4) {mk} tiny: choice rows built for every stream {nch}; prefix tokens equal; full_clean ran", all(v > 0 for v in nch.values()) and R["checks"]["ch_prefix_tokens_equal"]
              and R.get("full_clean", {}).get("acc") is not None, str(R.get("full_clean", {}))[:300])
        ok = True
        for s, src in (("CH2", "two"), ("CH1", "one"), ("CHB", "hop1")):
            for k, rw in enumerate(R["ch_rows"][s][0]):
                it = r["items"][rw["j"]]
                if src == "two":
                    fed = OLD._cloze_fixed(types.SimpleNamespace(tok=tk), R["items"][rw["j"]]["prompt"], it["answer"])[0]
                else:
                    fed = it[src]["fed"]
                bos = getattr(tk, "bos_token", None)
                pre = tk(((bos if bos and not fed.startswith(bos) else "") + fed), add_special_tokens=False).input_ids
                ok = ok and R["ch_ids"][s][0][k][: len(pre)] == pre and rw["n_pre"] == len(pre)
        check(f"(3/4) {mk} tiny: the prefix tokens of every choice prompt equal the tokens of its written prompt (encode of the fed text)", ok)
        check(f"(3/4) {mk} tiny: the first of the eight tokens is W2's greedy token", all(R["conds"][c]["W2_8"]["gen"][i][0] == R["conds"][c]["W2"]["pred"][i]
                                                                                           for c in R["conds"] for i in range(len(R["conds"][c]["W2"]["pred"]))))
        pc = R.get("prefix_check") or {}
        print("    prefix check:", json.dumps(pc)[:900])
        check(f"(3/4) {mk} tiny: prefix check logged for clean and the L0 arms", set(pc) == {"clean", f"{band_a}|L0mean", f"{band_a}|L0zero", f"{band_b}|L0mean"}, str(sorted(pc)))
        print("    example CH2:", json.dumps(R["ch_example"]["CH2"])[:300])
        print("    letter diag:", {c: {k: R["conds"][c]["CH2"].get(k) for k in ("removed_app", "removed_pre", "letter_ex_share_app_pos", "letter_skip_share_app_cells")} for c in R["conds"] if c != "clean"})
        return
    r = json.loads(saved.read_text())
    R = r["r53"]
    if sub == "r52":
        rc = []
        for b in (band_a,):
            for a52 in ("L0|mean", "L0|zero", "rand_raw|zero"):
                rc += [f"two|{b}|{a52}", f"one|{b}|{a52}"]
        rc += [f"two|{band_b}|L0|mean", f"one|{band_b}|L0|mean"]
        r52 = P.P52._run52(mk, "smoke", dict(cfg, tag="_cpu53ref", conds=rc, det_probe=False), _Vol(), _Vol())
        same = {}
        for c in rc:
            st, b, a1, a2 = c.split("|")
            a53 = {"L0|mean": "L0mean", "L0|zero": "L0zero", "rand_raw|zero": "rand_raw"}[f"{a1}|{a2}"]
            mine = R["conds"][f"{b}|{a53}"]["W2" if st == "two" else "W1"]
            same[c] = mine["vals"] == r52["conds"][c]["vals"] and mine["pred"] == r52["conds"][c]["pred"] and abs(mine["removed_old"] - r52["conds"][c]["removed_old"]) < 1e-12
        st_same = all(r["streams"][s][k] == r52["streams"][s][k] for s in ("two", "one", "hop1") for k in ("row_item", "tgt", "clean_ok", "batch_sizes"))
        check(f"(3/4) {mk} tiny: W2 and W1 equal Run 52 item by item (greedy token) and in removed norm ({len(rc)} conditions); streams equal", all(same.values()) and st_same,
              str([c for c, v in same.items() if not v]))
    elif sub == "r52b":
        r52b = P.P52B._run52b(mk, "smoke", dict(cfg, tag="_cpu53ref2", conds=[f"two|{band_a}|L0|mean", f"two|{band_a}|rand_raw|zero", f"two|{band_a}|L0|zero"]), _Vol(), _Vol())
        g_same = {k: R["conds"][f"{band_a}|{a}"]["W2_8"]["gen"] == r52b["conds"][f"two|{band_a}|{k}"]["gen"] for a, k in (("L0mean", "L0|mean"), ("rand_raw", "rand_raw|zero"), ("L0zero", "L0|zero"))}
        g_same["clean"] = R["conds"]["clean"]["W2_8"]["gen"] == r52b["streams"]["two"]["gen_clean"]
        check(f"(3/4) {mk} tiny: W2-8 equals Run 52b's loop token by token (L0 mean, rand_raw, L0 zero, clean)", all(g_same.values()), str(g_same))
    elif sub == "r34d":
        import run34d_probe as P34D

        OLD2 = P34D.P34.import_old(str(WS / P34.OLD_REL))
        patch_old(OLD2)
        r34d = P34D._run34d(mk, "smoke", dict(cfg, tag="_cpu53ref3", conds=["two|B24-39|OWNB|mean", "one|B24-39|OWNB|mean"]), _Vol(), _Vol())
        a, b = R["conds"]["EARLY-O|BOUT"], r34d["conds"]
        check("(3) qwen tiny: BRIDGE-OUT W2 / W1 equal Run 34d's OWNB mean item by item and in removed norm",
              a["W2"]["vals"] == b["two|B24-39|OWNB|mean"]["vals"] and a["W1"]["vals"] == b["one|B24-39|OWNB|mean"]["vals"]
              and abs(a["W2"]["removed_old"] - b["two|B24-39|OWNB|mean"]["removed_old"]) < 1e-12, f"{a['W2']['removed_old']} {b['two|B24-39|OWNB|mean']['removed_old']}")


def main() -> None:
    part = _opt("--part", "0")
    if part == "2":
        part2()
    else:
        P = load_probe()
        if part == "0":
            part0(P)
        elif part == "1":
            part1(P)
        elif part == "3":
            part_tiny(P, "qwen27", _opt("--sub", "run"))
        elif part == "4":
            part_tiny(P, "gemma27", _opt("--sub", "run"))
    print(f"\n{len(fails)} failure(s): {fails}" if fails else "\nALL PASS")


if __name__ == "__main__":
    main()
