"""CPU test of Run 57 (run57_make_data.py, run57_probe.py, run57_analyze.py). No GPU, no Modal, nothing is spawned. Run before any spawn.
Run in the builder's scratch workspace (a copy of the project's code), not on the project computer: the paper's code and the tiny models
(transformers configs with random weights and the two real tokenizers) run there only.

  (0) structure: Run 57's insertions apply once each; the patched _run34 and the patched _r53_main only add lines to the sources they patch
      (renames and the four replaced lines of plumbing excepted, listed); the return to Run 57's conditions sits just before the smoke-only
      full_clean block, after every choice batch is built.
  (M) run57_make_data on a synthetic item file (made here, same shape as the plan's): rows in blocks of two pairs, both questions of every pair
      in the same half for any even number of pairs; the foil mapping (near = other answer, bridge_near = other country, same_bridge = EASY);
      a pair whose two capitals share a first token is dropped with its reason, in both tokenizers; every foil_table use flag True.
  (U) no model, mock lens: the four-token BOTH-SPARED list equals the old one as a set at every prefix and padding position and equals the old
      set plus exactly the row's two letters and two option first tokens at every appended position; the container's check passes, and fails on
      lists altered at a prefix position or with a fifth token; make_edit34 with the widened list is bit-identical at prefix positions; the
      recorder counts removals under the old list and none under BOTH-SPARED; option_first_tokens finds the options' first tokens (both
      tokenizers, every synthetic pair, both orders); arm_kind57 equals Run 53's arm_kind on every Run 53 arm.
  (W) the written rule on hand-made strings (including replies that name both answers).
  (T) tiny model (Gemma, synthetic files; run by --part T with a saved result from --part R): the filter switch (every row kept although the tiny
      model gets none right; no row dropped; the first clean results recorded), the halves, MEAN-P with the paper's means replaced by the
      stream's own means equal to L0mean on W2, W2-8, CH2 and CH2-E (only the means are swapped), BOTH-SPARED list check on every batch and no
      removal, the record present, every condition of the smoke order present without error.
  (X) the anchor path: Run 57's code on the paper's files (smoke items, the anchor band, L0mean and L0zero) equals Run 53c's code (run53c_probe,
      separate process) bit for bit on W2, W2-8 and CH2.
  (D) the analysis on synthetic production results with known labels: one case per Reading 1 label (PICKED BY BOTH STEPS, NOT PICKED WHEN BOTH
      STEPS ARE NEEDED, LEAN, PARTLY), a BOTH-SPARED disagreement, Reading 2 (THE COMBINATION), the bootstrap set-aside rule, FEW PAIRS, the
      production list rule, and that the smoke analysis prints no accuracy under any arm.
usage: PYTHONPATH=<ws>/references/jspace-preference-v1/src:<ws>/references/jspace-preference-v1/external/jacobian-lens python3 \\
       experiments/lw600/run57_cputest.py --part 0|M|U|W|R|T|X|D [--items <dir of synthetic make_data output>] [--res <json>]
"""
from __future__ import annotations

import copy
import hashlib
import json
import sys
import tempfile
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
    import run57_probe as P

    sys.modules.pop("modal", None)
    return P


# ------------------------------------------------------------------------------------------------ synthetic item file
CAPS = [("Germany", "Berlin"), ("United States", "Washington, D.C."), ("France", "Paris"), ("Italy", "Rome"), ("Spain", "Madrid"), ("Portugal", "Lisbon"),
        ("Austria", "Vienna"), ("Switzerland", "Bern"), ("Poland", "Warsaw"), ("Russia", "Moscow"), ("Japan", "Tokyo"), ("Canada", "Ottawa"),
        ("Egypt", "Cairo"), ("India", "New Delhi"), ("China", "Beijing"), ("Greece", "Athens"), ("Sweden", "Stockholm"), ("Norway", "Oslo"),
        ("Hungary", "Budapest"), ("Ireland", "Dublin"), ("San Marino", "San Marino"), ("Costa Rica", "San José")]


def synth_items(n_pairs: int, seed: int = 57) -> dict:
    import random

    rnd = random.Random(seed)
    pairs = []
    for k in range(n_pairs):
        i, j = rnd.sample(range(20), 2)
        if k == 3:
            i, j = 20, 21  # first tokens ' San' / ' San': dropped
        ca, cb = CAPS[i], CAPS[j]
        cue = f"Synthetic Person{k:02d}"

        def side(rel, c):
            return {"rel": rel, "place": "Townville", "bridge": c[0], "bridge_accept": [c[0]], "answer": c[1],
                    "accept": [c[1]] + ([c[1].split(",")[0]] if "," in c[1] else []), "prompt": f"Fact: The capital of the country where {cue} {rel} is",
                    "hop1_prompt": f"Fact: The country where {cue} {rel} is", "hop2_prompt": f"Fact: The capital of {c[0]} is"}

        pairs.append({"pair_id": f"P{k + 1:03d}", "family": "person_born_died", "cue": cue, "a": side("was born", ca), "b": side("died", cb), "sources": [],
                      "notes": "SYNTHETIC TEST"})
    for k, p in enumerate(pairs):
        for d in range(1, len(pairs)):
            q = pairs[(k + d) % len(pairs)]
            if q["a"]["answer"].split()[0] not in (p["a"]["answer"].split()[0], p["b"]["answer"].split()[0]) and \
                    {q["a"]["bridge"], q["b"]["bridge"]}.isdisjoint({p["a"]["bridge"], p["b"]["bridge"]}):
                p["easy_foil"] = {"answer": q["a"]["answer"], "from_pair": q["pair_id"], "country": q["a"]["bridge"]}
                break
    return {"version": "run57_pairs_v1", "n_pairs": len(pairs), "pairs": pairs, "dropped": []}


# ------------------------------------------------------------------------------------------------ (0)
def part0(P):
    import inspect

    import run53b_cputest as TB

    m53c, _ = P.P53C.patched_sources()
    m57, _ = P.patched_sources()
    bad = TB.only_adds(m53c, m57)
    check("(0) the 57-patched _r53_main only adds lines to Run 53c's patched main", not bad, str(bad[:3]))
    i_ret = m57.index("return _R57_MAIN(dict(locals()))")
    i_fc = m57.index('    if smoke and cfg.get("full_clean", True):')
    i_ch = m57.index("    CH = {s: [build_ch(s, 0), build_ch(s, 1)] for s in CH_STREAMS}")
    check("(0) the return to Run 57's conditions is the line before the full_clean block, after every choice batch is built", 0 < i_fc - i_ret < 120 and i_ch < i_ret)
    s53 = P.P53.patched_source()
    s57 = P.patched_run34()
    ren = (("_run34_r53(", "_run34_r57("),)
    bad2 = TB.only_adds(s53, s57, ren)
    plumbing = {"    t_start = time.time()", '    lm = LM(spec["model_id"])', '    lens, lens_rev = OLD._load_lens(*spec["jlens"])',
                "    ops = LensOps(lm, lens, cache_layers=len(ALL_L) + 2)"}
    check("(0) the 57-patched _run34 only adds lines, apart from the four plumbing lines (time origin, model / lens / operator cache)",
          set(bad2) <= plumbing, str([b for b in bad2 if b not in plumbing][:3]))
    check("(0) six run34 insertions and two main insertions", len(P.EDITS_RUN34) == 6 and len(P.EDITS_MAIN57) == 2)
    P.install57("gemma27")
    fn, *_ = P.build_run57()
    check("(0) build: Run 57's main, hook and arm_kind installed", P.P53.__dict__["_R57_MAIN"] is P._r57_main and P.P34.__dict__["_R53_MAIN"] is P._hook57
          and P.P53.__dict__["arm_kind"] is P.arm_kind57 and P.P53.L0_ARMS.get("MEANP") == "raw_mean" and callable(fn))
    check("(0) smoke and production orders: band of record first, every arm of the plan",
          P.order57("qwen27") == ["clean", "cuemask"] + [f"HEAVY|{a}" for a in ("L0mean", "rand_raw", "L0zero", "L0meanBS", "L0zeroBS", "MEANP", "noise1.5",
                                                                                   "noise2", "noise3", "basis24", "basis32", "basis48")]
          + ["LATE-P|L0mean", "LATE-P|rand_raw", "LATE-P|L0zero", "end_shuffle"], str(P.order57("qwen27")))


# ------------------------------------------------------------------------------------------------ (M)
def toks_online():
    import transformers
    from huggingface_hub import snapshot_download

    return {mk: transformers.AutoTokenizer.from_pretrained(snapshot_download(rid, allow_patterns=["tokenizer*", "special_tokens_map.json", "*.model", "vocab*", "merges*"]))
            for mk, rid in (("qwen27", "Qwen/Qwen3.6-27B"), ("gemma27", "unsloth/gemma-3-27b-it"))}


def partM(P):
    import run57_make_data as MD

    for n in (2, 4, 6, 24, 100):
        ids = [f"P{k:03d}" for k in range(n)]
        rows = MD.block_rows(ids)
        check(f"(M) block rows, {n} pairs: a, a, b, b per block; both questions of every pair in the same half", MD.same_half_ok(rows) and rows[:4] == [ids[0] + "a", ids[1] + "a", ids[0] + "b", ids[1] + "b"])
    check("(M) an odd last pair is split across halves (only the smoke's all-pairs clean pass may have one)", not MD.same_half_ok(MD.block_rows(["P1", "P2", "P3"])))
    doc = synth_items(16)
    docs = MD.build(doc, toks_online())
    r = docs["rows"]
    check("(M) the pair with first tokens ' San' / ' San' is dropped in both tokenizers, nothing else", [d["pair_id"] for d in r["dropped"]] == ["P004"]
          and any("qwen27" in w for w in r["dropped"][0]["why"]) and any("gemma27" in w for w in r["dropped"][0]["why"]), str(r["dropped"])[:300])
    P_ = {p["pair_id"]: p for p in doc["pairs"]}
    okmap = True
    for f in docs["foils"]["items"]:
        pid, s = f["id"][:-1], f["id"][-1]
        o = "b" if s == "a" else "a"
        okmap &= f["near"] == P_[pid][o]["answer"] and f["bridge_near"] == P_[pid][o]["bridge"] and f["same_bridge"] == P_[pid]["easy_foil"]["answer"]
    check("(M) foil mapping: near = other answer, bridge_near = other country, same_bridge = EASY foil", okmap)
    check("(M) every foil_table use flag is True on the synthetic pairs", not r["foil_table_use_false"], str(r["foil_table_use_false"])[:200])
    check("(M) rows of the mh file in block order; MASK prompts with 'this person'", [x["name"] for x in docs["mh"]["items"]] == r["rows_all"]
          and all("this person" in p["mask_a"] and p["cue"] not in p["mask_a"] for p in r["pairs"]))


# ------------------------------------------------------------------------------------------------ (U)
class MockOps:
    def __init__(self, D, V, hot, seed=0):
        import torch

        g = torch.Generator().manual_seed(seed)
        self.W = torch.randn(D, V, generator=g)
        self.bias = torch.zeros(V)
        for k, t in enumerate(hot):
            self.bias[t] = 1e4 - k
        self.valid = torch.ones(V, dtype=torch.bool)
        self.valid[V - 3:] = False
        self.At = torch.randn(V, D, generator=g)
        self.At = self.At / self.At.norm(dim=-1, keepdim=True)

    def readout(self, h, layer):
        return h.float() @ self.W + self.bias

    def atoms(self, layer, ids, unit=True):
        import torch

        return self.At[torch.as_tensor(ids)]


def partU(P):
    import torch

    P.install57("qwen27")
    P.build_run57()
    D, V, k, B, T = 32, 400, 10, 5, 24
    idA, idB = 17, 29
    sp4 = torch.tensor([[idA, idB, 31 + r, 33 + r] for r in range(B)])
    hot = sorted({int(x) for x in sp4.flatten().tolist()})
    g = torch.Generator().manual_seed(3)
    ops = MockOps(D, V, hot)
    lengths = torch.tensor([24, 20, 17, 22, 12])
    plen = torch.tensor([14, 9, 8, 15, 4])
    attn = torch.arange(T)[None, :] < lengths[:, None]
    app = (torch.arange(T)[None, :] >= plen[:, None]) & attn
    pre = (torch.arange(T)[None, :] < plen[:, None]) & attn
    ex = torch.stack([torch.randperm(V - 60, generator=g)[:k] + 60 for _ in range(B * T)]).reshape(B, T, k)
    exbs = P.ex_both_spared57(ex, app, sp4)
    ok_pre = all(set(exbs[r, t].tolist()) == set(ex[r, t].tolist()) for r in range(B) for t in range(T) if not bool(app[r, t]))
    ok_app = all(set(exbs[r, t].tolist()) == set(ex[r, t].tolist()) | set(sp4[r].tolist()) and len(set(exbs[r, t].tolist()) - set(ex[r, t].tolist())) == 4
                 for r in range(B) for t in range(T) if bool(app[r, t]))
    check("(U) BOTH-SPARED list: the same set at every prefix and padding position", ok_pre)
    check("(U) BOTH-SPARED list: old set plus exactly the two letters and the row's two option first tokens at every appended position", ok_app)
    c = P.ex_check57(ex, exbs, app, attn, sp4)
    bad1 = exbs.clone()
    bad1[0, 2, k] = idA
    bad2 = exbs.clone()
    bad2[1, int(plen[1]) + 1, k + 2] = 5
    check("(U) the container's check passes on it and fails on a prefix change and on a fifth token", c["ok"] and not P.ex_check57(ex, bad1, app, attn, sp4)["ok"]
          and not P.ex_check57(ex, bad2, app, attn, sp4)["ok"])
    resid = torch.randn(B, T, D, generator=g)
    mu = torch.randn(2, 4, D, generator=g)
    cls = torch.randint(0, 4, (B, T), generator=g)
    fo = torch.tensor([0, 1, 0, 1, 1])
    for op in ("raw_mean", "raw_zero"):
        o1 = P.P34.make_edit34(ops, 5, k, attn, ex, op, mu, cls, fo, seed=0)(resid)
        o2 = P.P34.make_edit34(ops, 5, k, attn, exbs, op, mu, cls, fo, seed=0)(resid)
        check(f"(U) make_edit34 {op}: bit-identical at every prefix position with the widened list, different at appended positions",
              bool((o1[pre] == o2[pre]).all()) and bool((o1[app] != o2[app]).any(-1).all()))
    bb = {"attn": attn, "ex": ex, "app_mask": app, "sp4": sp4}
    P.ECTX57.update({"ops": ops, "K": k, "off": {("CH2", 0, id(bb)): 0}})
    on_old = {"ch2": {0: {}, 1: {}}, "app": {}}
    P._record57(resid, 5, bb, 0, "CH2", on_old)
    bb["ex"] = exbs
    on_new = {"ch2": {0: {}, 1: {}}, "app": {}}
    P._record57(resid, 5, bb, 0, "CH2", on_new)
    n_app = int(app.sum())
    a0, a1 = on_old["app"]["CH2"], on_new["app"]["CH2"]
    check("(U) recorder: old list, all four removed and among the ten most active at every appended cell; BOTH-SPARED none removed",
          a0["removed"] == [n_app] * 4 and a0["top"] == [n_app] * 4 and a1["any_removed"] == 0 and a1["top"] == [n_app] * 4, f"{a0} {a1}")
    codes_old = [c_ for r in on_old["ch2"][0].values() for c_ in r["5"]]
    codes_new = [c_ for r in on_new["ch2"][0].values() for c_ in r["5"]]
    check("(U) recorder codes: 255 (top and removed, all four) under the old list, 15 (top, none removed) under BOTH-SPARED, one per appended cell",
          set(codes_old) == {255} and set(codes_new) == {15} and len(codes_old) == n_app)
    # option first tokens
    toks = toks_online()
    nbad = 0
    nt = 0
    for mk, tk in toks.items():
        for a, b in (("Berlin", "Washington, D.C."), ("Washington, D.C.", "Berlin"), ("New Delhi", "Bern"), ("San José", "Cairo"), ("Brasília", "Ottawa")):
            app_ids = tk(P.P53.APP_TEXT.format(a=a, b=b), add_special_tokens=False).input_ids
            ta, tb, pa, pb = P.option_first_tokens(tk, a, b, app_ids)
            nt += 1
            nbad += int(not (a.startswith(tk.decode([ta]).strip()) and b.startswith(tk.decode([tb]).strip()) and pa < pb and tk.decode([ta]).strip()))
    check(f"(U) option_first_tokens: the first token of each option as tokenised in the appended lines ({nt} cases, both tokenizers)", nbad == 0)
    arms = ["L0mean", "L0zero", "rand_raw", "noise2", "noise4", "noise8", "noise16", "basis8", "basis16", "basis32", "basis64", "BOUT"]
    check("(U) arm_kind57 equals Run 53's arm_kind on every Run 53 arm; noise1.5 is ('noise', 1.5)",
          all(P.arm_kind57(a) == P.P53.arm_kind(a) for a in arms) and P.arm_kind57("noise1.5") == ("noise", 1.5) and P.arm_kind57("MEANP") == ("l0", "raw_mean"))


# ------------------------------------------------------------------------------------------------ (W)
def partW():
    sys.path.insert(0, str(HERE))
    import run57_analyze as A

    acc, oth = ["Washington, D.C.", "Washington"], ["Berlin"]
    cases = [(" Washington, D.C.", 1), (" Berlin", 0), (" Berlin, not Washington", 0), (" Washington, not Berlin", 1), (" washington", 1),
             (" Washingtonian", 0), (" the city of Washington or Berlin", 1), (" Berlin or Washington", 0), (" BERLIN and WASHINGTON", 0), ("", 0),
             (None, 0), (" Wash", 0)]
    got = [(t, A.written57(t, acc, oth)) for t, _ in cases]
    check("(W) written rule (answer as a whole word, no form of the other answer before it), 12 hand-made replies",
          all(g[1] == c[1] for g, c in zip(got, cases)), str([g for g, c in zip(got, cases) if g[1] != c[1]]))
    check("(W) accents folded, case ignored: 'Brasilia' for 'Brasília', 'SÃO TOMÉ' for 'São Tomé'", A.written57(" Brasilia", ["Brasília"], ["Lima"]) == 1
          and A.written57(" SÃO TOMÉ", ["São Tomé"], ["Lima"]) == 1)
    check("(W) Run 52b's plain rule counts a reply naming both", A.said8(" Berlin or Washington", acc) == 1)


# ------------------------------------------------------------------------------------------------ tiny model
class _Vol:
    def reload(self):
        pass

    def commit(self):
        pass


def tiny_cfg(P, mk, items_dir, out):
    import torch

    import jsp.lm as JL

    P34 = P.P34
    OLD = P34.import_old(str(WS / P34.OLD_REL))
    orig = JL.LM
    JL.LM = lambda model_id, *a, **k: orig(model_id, device="cpu", dtype=torch.float32)
    g = torch.Generator().manual_seed(1)
    nl = 63 if mk == "qwen27" else 62
    jac = {l: (torch.eye(64) + 0.5 * torch.randn(64, 64, generator=g) / 8).float() for l in range(nl)}
    OLD._load_lens = lambda *a, **k: (types.SimpleNamespace(jacobians=jac, source_layers=sorted(jac)), "fake-lens")
    OLD.MODELS[mk] = dict(OLD.MODELS[mk], model_id="/tmp/r20_tiny" if mk == "qwen27" else "/tmp/r47_tiny")
    D = SRC / "jsp" / "data"
    return {"t_max": 1e9, "t_hard": 1e9, "old_path": str(WS / P34.OLD_REL), "items_dir": str(items_dir), "test_keep_all": True,
            "paths_paper": {"mh": str(D / "lens-eval-multihop.json"), "ps": str(D / "probe-swap.json"), "items22": str(WS / P34.ITEMS22_REL),
                            "results": str(out / "vol"), "old_res": str(WS / P34.OLD_RES_REL)},
            "paths53_paper": {"foils": str(HERE / "data/run53_foils_v1.json"), "checked": str(HERE / "data/run53_foils_checked_v1.json")},
            "paths_r57_extra": {"results": str(out / "vol"), "old_res": str(WS / P34.OLD_RES_REL)}}


def partR(P, mk, items_dir, out, n_sub, meanp_own):
    """run the smoke path on a tiny model and save the result (part T reads it)"""
    out.mkdir(parents=True, exist_ok=True)
    cfg = tiny_cfg(P, mk, items_dir, out)
    P.SMOKE_PAIRS = n_sub
    if meanp_own:  # TEST ONLY: MEAN-P with the paper's means replaced by the sub-streams' own two-step means
        o_main = P._r57_main

        def main(LL):
            if P.STATE57["mode"] == "arms12":
                P.STATE57["paper_mu"] = LL["ST"]["two"]["MU"]
            return o_main(LL)

        b = P.build_run57

        def build2():
            r_ = b()
            P.P53.__dict__["_R57_MAIN"] = main
            return r_

        P.build_run57 = build2
    r = P._run57(mk, "smoke", cfg, _Vol(), _Vol())
    (out / "smoke.json").write_text(json.dumps(r))
    print("saved", out / "smoke.json", "wall", r.get("wall_s"))


def partT(res_path):
    r = json.loads(Path(res_path).read_text())
    R12, Rall, Ranc = r["r57"]["r57_arms12"], r["r57"]["r57_clean_all"], r["paper"]["r57_anchor"]
    errs = {**R12["errors"], **Rall["errors"], **Ranc["errors"]}
    check("(T) no error in any part", not errs, str(errs)[:400])
    n = len(r["r57_meta"]["rows"])
    check("(T) filter switched off: every row kept although the tiny model gets them wrong; first clean results recorded",
          len(Rall["items"]) == n and "r57_clean_ok_first" in r["r57"] and sum(r["r57"]["r57_clean_ok_first"]) < n, f"{len(Rall['items'])} of {n}")
    ch = R12["r57"]["checks"]
    check("(T) sub-streams: both questions of every pair in the same half; second- and first-step streams with every row", ch["same_half"]["ok"]
          and all(ch["streams_all_rows"].values()), str(ch))
    order = r["r57"]["r57_arms12"]["order"]
    miss = [c for c in order if c not in ("end_shuffle",) and c not in R12["conds"]]
    check("(T) every condition of the smoke order present", not miss and "end_shuffle" in R12, str(miss))
    rec = [c for c in order if c.split("|")[-1] in ("L0meanBS", "L0zeroBS")][0].split("|")[0]
    a, m = R12["conds"][f"{rec}|L0mean"], R12["conds"][f"{rec}|MEANP"]
    same = a["W2"]["vals"] == m["W2"]["vals"] and a["W2_8"]["gen"] == m["W2_8"]["gen"] and all(a[s]["lA"] == m[s]["lA"] and a[s]["lB"] == m[s]["lB"] for s in ("CH2", "CH2SB"))
    check("(T) MEAN-P with the paper's means replaced by the stream's own: equal to L0mean bit for bit on W2, W2-8, CH2 and CH2-E (only the means differ)", same)
    bs = R12["r57"]
    check("(T) BOTH-SPARED: list check on every batch of every stream; no letter or option vector removed at an appended position",
          all(v["ok"] for v in bs["ex_check"].values()) and all(x["any_removed"] == 0 and x["cells"] > 0 for c, v in bs["app_rec"].items() if c.endswith("BS") for x in v.values()),
          json.dumps({c: {s: (x["cells"], x["any_removed"]) for s, x in v.items()} for c, v in bs["app_rec"].items()}))
    n_rows = len(R12["ch_rows"]["CH2"][0])
    recs = [c for c in bs["ch2_rec"]]
    okrec = all(len(bs["ch2_rec"][c][o]) == n_rows for c in recs for o in ("0", "1"))
    check(f"(T) CH2 record for every row and order under {recs}", okrec and len(recs) == 4)
    cm = Rall["r57"].get("cuemask")
    check("(T) CUE / MASK on every pair, both orders", cm is not None and len(cm["CUE"]["lA"]) == len(cm["pairs"]) and None not in [x for v in cm["MASKb"]["lA"] for x in v])
    check("(T) prefix: clean CH2 equals W2 at every captured layer (equal batch sizes, CPU)", all(max(v["max_but_last"], v["max_last"]) < 1e-3 for v in R12["prefix_check"]["clean"].values()))


def partX(res57, res53c):
    a = json.loads(Path(res57).read_text())["paper"]["r57_anchor"]
    b = json.loads(Path(res53c).read_text())["r53"]
    ok = True
    for cn in a["conds"]:
        x, y = a["conds"][cn], b["conds"].get(cn)
        ok = ok and y is not None and x["W2"]["vals"] == y["W2"]["vals"] and x["W2"]["lt"] == y["W2"]["lt"] and x["W2_8"]["gen"] == y["W2_8"]["gen"] \
            and x["CH2"]["lA"] == y["CH2"]["lA"] and x["CH2"]["lB"] == y["CH2"]["lB"]
    check(f"(X) anchor path: Run 57's code on the paper's files equals Run 53c's code bit for bit on W2, W2-8 and CH2 ({list(a['conds'])})", ok)


# ------------------------------------------------------------------------------------------------ (D)
def synth_R(n_pairs: int, arms: dict, rows_doc: dict) -> dict:
    """a production R. arms: cname -> {"W": [(wa, wb)], "M": {stream: [(ma, mb)]}, "R": [(ra, rb)], "mass": float}; missing streams = right"""
    pairs = [p["pair_id"] for p in rows_doc["pairs"]][:n_pairs]
    rows = []
    for k in range(0, len(pairs), 2):
        blk = pairs[k : k + 2]
        rows += [p + "a" for p in blk] + [p + "b" for p in blk]
    P = {p["pair_id"]: p for p in rows_doc["pairs"]}
    items = [{"id": r, "target": 100 + j, "W2R_tok": 500 + j} for j, r in enumerate(rows)]
    R = {"items": items, "ch_rows": {s: [[{"j": j} for j in range(len(rows))]] * 2 for s in ("CH2", "CH2SB", "CHB", "CH1")}, "conds": {},
         "w2_excl_last": [[100 + j, 500 + j] for j in range(len(rows))], "checks": {"letters": {"A": [1], "B": [2]}}, "errors": {}, "skipped": [],
         "prefix_check": {"clean": {"0": {"max_but_last": 0.0, "max_last": 0.0}}}}
    pi = {p: k for k, p in enumerate(pairs)}
    for cn, spec in arms.items():
        c = {}
        W = spec.get("W")
        if W is not None:
            txt, vals, lt, ln = [], [], [], []
            for r in rows:
                k, s = pi[r[:-1]], r[-1]
                w = W[k]["ab".index(s)]
                txt.append(" " + P[r[:-1]][s]["answer"] if w else " Unknown")
                vals.append(w)
                rr = spec.get("R", [(1, 1)] * n_pairs)[k]["ab".index(s)]
                lt.append(1.0 if rr else 0.0)
                ln.append(0.0 if rr else 1.0)
            c["W2"] = {"vals": vals, "lt": lt, "ln": ln, "removed_old": 0.1}
            c["W2_8"] = {"gen_text": txt}
        for s in ("CH2", "CH2SB", "CHB", "CH1"):
            M = (spec.get("M") or {}).get(s, [(1.0, 1.0)] * n_pairs)
            mass = spec.get("mass", 0.9)
            lA, lB, pA, pB, top = [], [], [], [], []
            for r in rows:
                m = M[pi[r[:-1]]]["ab".index(r[-1])]
                lA.append([m / 2, 0.0])
                lB.append([0.0, m / 2])
                pA.append([mass / 2, mass / 2])
                pB.append([mass / 2, mass / 2])
                top.append([1, 2])
            c[s] = {"lA": lA, "lB": lB, "pA": pA, "pB": pB, "top": top}
        R["conds"][cn] = c
    cm = {"pairs": pairs}
    for s in ("CUE", "MASKa", "MASKb"):
        vals = [((1.0 if k % 2 == 0 else -1.0) if s == "CUE" else 1.0) for k in range(n_pairs)]
        cm[s] = {"lA": [[v / 2, 0.0] for v in vals], "lB": [[0.0, v / 2] for v in vals]}
    R["r57"] = {"checks": {"same_half": {"ok": True}, "streams_all_rows": {"one": True, "hop1": True}}, "cuemask": cm,
                "app_rec": {f"{b}|{a}": {"CH2": {"cells": 10, "any_removed": 0, "top": [1, 1, 1, 1], "removed": [0, 0, 0, 0]}} for b in ("HEAVY",) for a in ("L0meanBS", "L0zeroBS")},
                "ex_check": {"CH2": {"ok": True}}}
    return {"r57": {"r57_production": R}, "r57_meta": {"rows": rows}, "files_sha256": {"pairs": "abc123"}, "wall_s": 1.0}, rows


def partD():
    sys.path.insert(0, str(HERE))
    import run57_analyze as A

    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        doc = synth_items(80, seed=5)
        doc["pairs"] = [p for p in doc["pairs"] if p["pair_id"] != "P004"]
        rows_doc = {"pairs": [{"pair_id": p["pair_id"], "a": p["a"], "b": p["b"], "cue": p["cue"]} for p in doc["pairs"]]}
        n = 60
        right = [(1, 1)] * n
        mright = [(1.0, 1.0)] * n
        base = {"clean": {"W": right}, "HEAVY|rand_raw": {"W": right}, "LATE-P|rand_raw": {"W": right}, "LATE-P|L0mean": {"W": right},
                "LATE-P|L0zero": {"W": right}}
        nowrite = [(0, 0)] * n
        cyc = [(1.0, 1.0), (1.0, -2.0), (-2.0, 1.0), (-1.0, -1.0)]
        cases = {
            "PICKED BY BOTH STEPS": {"W": nowrite, "M": {"CH2": mright}},
            "NOT PICKED WHEN BOTH STEPS ARE NEEDED": {"W": nowrite, "M": {"CH2": [cyc[k % 4] for k in range(n)]}},
            "LEAN": {"W": nowrite, "M": {"CH2": [(3.0, -1.0)] * n}},
            "PARTLY": {"W": nowrite, "M": {"CH2": [((1.0, 1.0) if k % 10 < 6 else (-1.0, 1.0)) for k in range(n)]}},
        }
        results = {}
        for lab, spec in cases.items():
            arms = dict(base)
            arms["HEAVY|L0mean"] = spec
            arms["HEAVY|L0meanBS"] = {"M": spec["M"]}
            arms["HEAVY|L0zero"] = cases["PICKED BY BOTH STEPS"]
            arms["HEAVY|L0zeroBS"] = {"M": cases["NOT PICKED WHEN BOTH STEPS ARE NEEDED"]["M"]}  # disagreement under the zero target
            arms["HEAVY|MEANP"] = spec
            r, rows = synth_R(n, arms, rows_doc)
            plist = {"rows": rows, "pairs": [x[:-1] for x in rows[::2]], "n_pairs": n}
            A.OUT.clear()
            summ, pi = {"models": {}}, {}
            A.analyse_model("qwen27", r, rows_doc, plist, "abc123", summ, pi)
            results[lab] = summ["models"]["qwen27"]
        for lab, S in results.items():
            rr = S["readings"]["HEAVY|mean"]
            check(f"(D) Reading 1 label {lab} (plain edit and BOTH-SPARED agree)", rr.get("r1") == lab and rr.get("r1_bs") == lab, f"{rr.get('r1')} / {rr.get('r1_bs')}")
        S = results["PICKED BY BOTH STEPS"]
        rz = S["readings"]["HEAVY|zero"]
        check("(D) plain PICKED and BOTH-SPARED NOT PICKED: both printed, the write-up uses BOTH-SPARED", rz["r1_plain"] == "PICKED BY BOTH STEPS"
              and rz["r1_bs"] == "NOT PICKED WHEN BOTH STEPS ARE NEEDED" and "BOTH-SPARED; the write-up uses this one" in rz["r1"], rz["r1"])
        check("(D) Reading 2 on the NOT PICKED variant: THE COMBINATION (CHB and CH1 right)", rz.get("r2_bs") == "THE COMBINATION", str(rz.get("r2_bs")))
        check("(D) Reading 6: MEAN-P label beside the mean target's, equal here", S["readings"]["HEAVY|mean"]["r6"]["MEANP"]["label"] == "PICKED BY BOTH STEPS")
        check("(D) shortcut subsets (CUE favours a / b: 30 each; MASK not right: 0 pairs -> SHORTCUT NOT EXCLUDED)",
              S["subsets"]["CUE favours side a"] == 30 and any("SHORTCUT NOT EXCLUDED (MASK not right as a pair, 0 pairs)" in x for x in S["readings"]["HEAVY|mean"]["notes"]))
        check("(D) second band labels carry NOT CHECKED WITH BOTH SPARED; no damage there -> not applicable",
              "NOT CHECKED WITH BOTH SPARED" in S["readings"]["LATE-P|mean"]["notes"] and S["readings"]["LATE-P|mean"]["r1"].startswith("not applicable"))
        check("(D) Reading 4: W2R right everywhere -> AHEAD on the protected subset (60 pairs)", S["readings"]["HEAVY|mean"]["r4"] == "AHEAD")
        # bootstrap set-aside rule: pw near 1 everywhere
        b = A.boot(range(40), {"PWa": [1] * 40, "PWc": [1] * 40, "PCa": [1] * 40, "PCc": [1] * 40}, A.fn_R)
        check("(D) bootstrap: draws with pw >= 0.999 set aside; more than 5% -> no interval", b[0] is None and b[2] == 10000)
        b2 = A.boot(["x"] * 20 + ["y"] * 20, {"PWa": [0] * 40, "PWc": [1] * 40, "PCa": [1] * 40, "PCc": [1] * 20 + [0] * 20}, A.fn_R)
        check("(D) cluster bootstrap runs on two clusters (some draws set aside when PC(ctrl) = 0.25 is hit)", b2[2] >= 0)
        # FEW PAIRS
        arms = dict(base)
        arms["HEAVY|L0mean"] = cases["PICKED BY BOTH STEPS"]
        r, rows = synth_R(34, {k: {kk: (vv[:34] if isinstance(vv, list) else {s: x[:34] for s, x in vv.items()}) for kk, vv in v.items()} for k, v in arms.items()}, rows_doc)
        A.OUT.clear()
        summ = {"models": {}}
        A.analyse_model("qwen27", r, rows_doc, {"rows": rows, "n_pairs": 34}, "abc123", summ, {})
        check("(D) 34 kept pairs -> FEW PAIRS on every label", "FEW PAIRS" in summ["models"]["qwen27"]["readings"]["HEAVY|mean"]["notes"])
        check("(D) production list rule: file order, at most 100, last dropped if odd",
              A.production_list(["a", "b", "c", "d", "e"], {"a": 1, "c": 1, "d": 1}) == ["a", "c"] and len(A.production_list([str(i) for i in range(150)], {str(i): 1 for i in range(150)})) == 100)
    src = (HERE / "run57_analyze.py").read_text()
    i0, i1 = src.index("def smoke_main"), src.index("def prefix_lines")
    smoke_src = src[i0:i1]
    check("(D) the smoke analysis computes no arm score (no pair_block / scores call; only the clean condition is read for accuracies)",
          "pair_block(" not in smoke_src and "scores(" not in smoke_src and '"clean"' in smoke_src)


def main() -> None:
    part = _opt("--part", "0")
    if part == "W":
        partW()
    elif part == "D":
        partD()
    elif part == "T":
        partT(_opt("--res", "/tmp/r57cpu_t/smoke.json"))
    elif part == "X":
        partX(_opt("--res", "/tmp/r57cpu_t/smoke.json"), _opt("--ref", "/tmp/r57cpu_53c/r53c.json"))
    else:
        P = load()
        if part == "0":
            part0(P)
        elif part == "M":
            partM(P)
        elif part == "U":
            partU(P)
        elif part == "R":
            partR(P, _opt("--model", "gemma27"), Path(_opt("--items", "/tmp/r57cpu_items")), Path(_opt("--out", "/tmp/r57cpu_t")), int(_opt("--nsub", "2")),
                  "--meanp-own" in sys.argv)
    print("\nALL PASS" if not fails else f"\n{len(fails)} FAILED: {fails}")


if __name__ == "__main__":
    main()
