"""CPU test of experiments/lw600/run44_probe.py and run44_analyze.py (Run 44). No GPU, no Modal, nothing is spawned.

1. Fixed lists: Run 20 B's 153 kept items, the 77 unnamed items (J chat NAME failures), the 67 hard foils (56 on unnamed items), equal in
   Run 20 B, Run 24 B and Run 25 B.
2. Pure logic: the four options and their rotations for every kept item (four distinct options, the name at position r in rotation r);
   scoring rules of the pre-registration on synthetic outputs; the three labels and the credence rule.
3. Prompts: every reader's prompt for a handful of items, printed (the real chat template, tokenizer of the tiny model = Qwen3.6-27B's).
4. End to end on a tiny random model with Qwen3.6-27B's architecture and tokenizer and a fake lens (as run25_cputest.py, bands shrunk to
   their first, middle and last layer): run44_probe._run20 smoke with every arm and reader, then run44_analyze on the result.
usage: OMP_NUM_THREADS=2 python3 experiments/lw600/run44_cputest.py [--tiny /tmp/r20_tiny] [--out /tmp/r44_cpu]
"""
from __future__ import annotations

import json
import sys
import time
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
WS = HERE.parents[1]
SRC = WS / "references" / "jspace-preference-v1" / "src"
LW = WS / "results" / "lw600"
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


def main() -> None:
    tiny = _opt("--tiny", "/tmp/r20_tiny")
    out = Path(_opt("--out", "/tmp/r44_cpu"))
    out.mkdir(parents=True, exist_ok=True)
    sys.path[:0] = [str(HERE), str(SRC)]
    sys.modules["modal"] = None
    import run44_analyze as AN
    import run44_probe as P

    items = json.load(open(HERE / "data" / "anomia_items_v1.json"))["items"]
    b20 = json.load(open(LW / "run20_parts" / "qwen27_run_B.json"))
    b24 = json.load(open(LW / "run24_parts" / "qwen27_run_b.json"))
    b25 = json.load(open(LW / "run25_parts" / "qwen27_run_b.json"))
    keep_f = json.load(open(HERE / "data" / "run15_keep_items.json"))["keep_items"]
    # ---------------------------------------------------------------- 1. fixed lists
    keep = b20["items"]["keep_items"]
    hd = {int(i): w for i, w in b20["hard"]}
    rows = b20["anomia"]["a_name"]["rows"]
    jn = b20["anomia"]["a_name"]["conds"][AN.J]
    unnamed = sorted(rows[int(k)]["item"] for k, o in jn.items() if o["correct"] == 0 and rows[int(k)]["item"] in keep)
    check("153 kept items, the same in Run 20 B, 24 B, 25 B and data/run15_keep_items.json", len(keep) == 153 and keep == b24["items"]["keep_items"]
          == b25["items"]["keep_items"] == keep_f)
    check("77 unnamed items (Run 20 B J chat NAME failures)", len(unnamed) == 77, str(len(unnamed)))
    check("67 hard foils, the same list in Run 20 B, Run 24 B and Run 25 B, all on kept items", len(hd) == 67 and b20["hard"] == b24["hard"] == b25["hard"]
          and all(i in keep for i in hd))
    check("56 unnamed items have a hard foil (digest E34)", sum(i in hd for i in unnamed) == 56, str(sum(i in hd for i in unnamed)))
    # ---------------------------------------------------------------- 2. pure logic
    O = {i: P.opts4(i, items, hd) for i in keep}
    check("four distinct options for every kept item, the name first", all(len({o.lower() for o in v[0]}) == 4 and v[0][0] == items[i]["name"] for i, v in O.items()))
    check("third option = the hard foil where it has one and it does not repeat; otherwise a next item's foil", all(
        (v[0][2] == hd[i]) == (v[1] == "hard") for i, v in O.items() if i in hd) and all(v[1] != "hard" for i, v in O.items() if i not in hd))
    rep = {i: v for i, v in O.items() if v[1] not in ("hard", "next_foil")}
    print("   third option repeated an option (replaced by the next item's foil):", {items[i]["name"]: v for i, v in rep.items()})
    check("fourth option from another category, and not in the item's accept list", all(
        any(x["name"] == v[0][3] and x["category"] != items[i]["category"] for x in items) and v[0][3].lower() not in items[i]["accept"] for i, v in O.items()))
    rots_ok = all(P.rot4(v[0], r)[r] == v[0][0] and sorted(P.rot4(v[0], r)) == sorted(v[0]) for v in O.values() for r in range(4))
    check("rotation r puts the name at position r and is a permutation", rots_ok)
    print("   rotations of item 0:", [P.rot4(O[0][0], r) for r in range(4)])
    acc = items[0]["accept"]
    check("written coder: 'Cat.' right, 'Dog' wrong, 'The cat' wrong (first word), 'cats' right", AN.w_right("Cat.", acc) and not AN.w_right("Dog", acc)
          and not AN.w_right("The cat", acc) and AN.w_right("cats", acc))
    check("both orders / three of four", AN.both_orders({0: True, 1: True}) and not AN.both_orders({0: True, 1: False}) and not AN.both_orders({0: True})
          and AN.three_of_four({0: True, 1: True, 2: True, 3: False}) and not AN.three_of_four({0: True, 1: True, 2: False, 3: False}))
    check("RECOG sign: order 0 right if z > 0, order 1 right if z < 0", AN.recog_right(1.0, 0) and not AN.recog_right(1.0, 1) and AN.recog_right(-0.5, 1))
    check("LETTER4: right only if the name's letter beats each other letter", AN.l4_right([3, 1, 2, 0], 0) and not AN.l4_right([3, 3.5, 2, 0], 0)
          and AN.l4_right([0, 0, 5, 1], 2) and abs(AN.l4_margin([1.0, 0.0, 0.0, 0.0], 0) - (1.0 - AN.lse([0.0, 0.0, 0.0]))) < 1e-12)
    check("VERIFY: yes beats no for the name and no beats yes for the foil", AN.verify_right(1.0, -1.0) and not AN.verify_right(1.0, 0.5) and not AN.verify_right(-1, -1))
    check("wrong-answer kinds", AN.wrong_kind("Dog", acc, "dog", "tobias", ["cat", "dog", "tobias", "trains"]) == "foil"
          and AN.wrong_kind("Tobias", acc, "dog", "tobias", ["cat", "dog", "tobias", "trains"]) == "hard foil"
          and AN.wrong_kind("trains", acc, "dog", "tobias", ["cat", "dog", "tobias", "trains"]) == "other listed option"
          and AN.wrong_kind("Hamster", acc, "dog", None, ["cat", "dog"]) == "unlisted word" and AN.wrong_kind("", acc, "dog", None, ["cat", "dog"]) == "empty")
    check("Reading 1 labels", AN.label1(0.85, 0.80).startswith("THE NAME CAN") and AN.label1(0.90, 0.79) == "PARTIAL" and AN.label1(0.60, 0.9) == "THE NAME CANNOT BE WRITTEN"
          and AN.label1(0.61, 0.9) == "PARTIAL")
    check("Reading 2 / 3 labels", AN.label2(0.90) == "THE CHOICE SURVIVES FOUR OPTIONS" and AN.label2(0.70) == "THE CHOICE WAS EASY" and AN.label2(0.8) == "PARTIAL"
          and AN.label3(0.80) == "VERIFICATION SURVIVES" and AN.label3(0.60) == "VERIFICATION FALLS" and AN.label3(0.7) == "PARTIAL")
    c1 = AN.credence("THE NAME CAN BE WRITTEN WHEN IT IS ON THE PAGE", "THE CHOICE SURVIVES FOUR OPTIONS")
    c2 = AN.credence("THE NAME CANNOT BE WRITTEN", "PARTIAL")
    c3 = AN.credence("PARTIAL", "THE CHOICE WAS EASY")
    c4 = AN.credence("PARTIAL", "THE CHOICE SURVIVES FOUR OPTIONS")
    c5 = AN.credence("THE NAME CANNOT BE WRITTEN", "THE CHOICE WAS EASY")
    check("credence rule: 0.90 / 0.50 / 0.55 / 0.75; both CANNOT and EASY flagged", c1[0] == 0.90 and c2[0] == 0.50 and c3[0] == 0.55 and c4[0] == 0.75 and c5[2] is not None,
          str([c1, c2, c3, c4, c5]))
    d_, c_ = AN.sdt(9, 10, 1, 10)
    check("signal detection: d' > 0 and c near 0 for symmetric rates", d_ > 2 and abs(c_) < 1e-9, f"{d_:.3f} {c_:.3f}")
    # ---------------------------------------------------------------- 3 and 4. tiny model, prompts, end to end
    import torch

    import jsp.lm as JL

    R2 = P._mods()[0]
    P.PATHS.update({"items": str(WS / P.ITEMS_REL), "fict": str(WS / P.FICT_REL), "th": str(WS / P.TH_REL), "th_keep": str(WS / P.TH_KEEP_REL),
                    "pool": str(WS / P.POOL_REL), "results": str(out / "vol")})
    small = {k: sorted({v[0], (v[0] + v[-1]) // 2, v[-1]}) for k, v in P.BANDS.items()}
    P.BANDS.clear()
    P.BANDS.update(small)
    P.LAYERS[:] = sorted({l for v in P.BANDS.values() for l in v})
    R2.MODELS["qwen27"] = dict(R2.MODELS["qwen27"], model_id=tiny, band=list(P.BANDS["29-59"]))
    orig_lm = JL.LM
    JL.LM = lambda model_id, *a, **k: orig_lm(model_id, device="cpu", dtype=torch.float32)
    D = 64
    g = torch.Generator().manual_seed(1)
    jac = {l: (torch.eye(D) + 0.5 * torch.randn(D, D, generator=g) / D**0.5).float() for l in range(63)}
    R2._load_lens = lambda *a, **k: (types.SimpleNamespace(jacobians=jac, source_layers=sorted(jac)), "fake-lens")
    R5 = P._mods()[2]
    R5.smoke_idx = lambda n: [0, 13, 45, 70]  # 4 items: a hard foil (cat), a non-kept item (13), the two repeat cases (violin, brain)
    sm = R5.smoke_idx(len(items))
    cfg = {"tag": "_cpu", "parts": "B", "t_max": 1e9, "t_hard": 1e9, "load_kill": 600, "hard": b20["hard"], "keep_items": keep, "text_smoke_n": 9,
           "text_parts": ["csub", "crest"]}
    t0 = time.time()
    r = P._run20("qwen27", "smoke", cfg, _Vol(), _Vol())
    print(f"end to end {time.time() - t0:.0f}s", flush=True)
    for ln in r.get("log", []):
        print("   ", ln[:260])
    check("no errors, done", not r.get("errors") and r.get("done"), str(list((r.get("errors") or {}).items())[:1])[:3000])
    check("arms in the pre-registered order: clean, J, rs, Z, LL", r.get("arms") == [AN.CLEAN, AN.J, AN.RS, AN.Z, AN.LL], str(r.get("arms")))
    A = r["anomia"]
    sets = ["a_name", "a_recog", "w2", "w2h", "w4", "l4", "ver"]
    check("every arm ran every reader", all(arm in A[sn]["conds"] for sn in sets for arm in AN.ARMS), str({sn: list(A[sn]["conds"]) for sn in sets}))
    nk = [i for i in sm if i in keep]
    nh = [i for i in nk if i in hd]
    want = {"a_name": len(nk), "a_recog": 2 * len(nk), "w2": 2 * len(nk), "w2h": 2 * len(nh), "w4": 4 * len(nk), "l4": 4 * len(nk), "ver": 2 * len(nk) + len(nh)}
    got = {sn: len(A[sn]["conds"][AN.J]) for sn in sets}
    check("lesion arms: prompt counts per reader (kept smoke items; hard foils where present)", got == want, f"{got} vs {want}")
    check("written readers generate text and are coded; lettered readers have 4 letter LSEs; VERIFY has y", all("text" in o and "correct" in o for sn in ("w2", "w2h", "w4")
          for o in A[sn]["conds"][AN.J].values()) and all(len(o["l"]) == 4 for o in A["l4"]["conds"][AN.J].values()) and all("y" in o for o in A["ver"]["conds"][AN.J].values()))
    check("top-10 and aligned-reset logs on the written-choice prompts for J, rs and Z (every band layer), not for clean or LL",
          all("nt10" in o and len(o["al"]) == len(P.BANDS[r["arm_specs"][arm]["band"]]) for arm in (AN.J, AN.RS, AN.Z) for sn in ("w2", "w2h", "w4")
              for o in A[sn]["conds"][arm].values())
          and not any("nt10" in o for arm in (AN.CLEAN, AN.LL) for sn in ("w2", "w4") for o in A[sn]["conds"][arm].values()))
    check("Z: zero target differs from J (step-0 NAME margins) and has its 300-text damage", max(abs(A["a_name"]["conds"][AN.Z][k]["margin"] - A["a_name"]["conds"][AN.J][k]["margin"])
                                                                                           for k in A["a_name"]["conds"][AN.J]) > 1e-6 and r["text"].get(AN.Z, {}).get("own") == "chat")
    check("no text damage rerun for clean, J, rs, LL", all(x not in r["text"] for x in (AN.CLEAN, AN.J, AN.RS, AN.LL)))
    check("prompts saved for every reader", all(len(A[sn]["prompts"]) == len(A[sn]["rows"]) for sn in sets))
    check("saved on the volume path", (out / "vol" / "lw600" / "run44" / "qwen27" / "smoke_cpu" / "results.json").exists())
    # the Z operator: one layer, zero target = h - P_A h with J's selection
    from jsp.lens import LensOps

    R2n, R4n, R5n, R9C, R9D, LLOP = P._mods()
    lm = JL.LM(tiny)
    ops = LensOps(lm, R2._load_lens()[0], cache_layers=4)
    b = lm.encode(["The capital of France is Paris.", "A short text about cats."])
    attn = b.attn.bool()
    h = lm.run(b, capture=[30]).acts[30].float()
    cls = R2._position_classes(attn)
    fo = torch.as_tensor([1, 0])
    ex = torch.randint(0, 1000, (2, h.shape[1], 10))
    zmu = torch.zeros(2, 3, D)
    hz = R9C._jin_edit_u(ops, R2, 30, 10, attn, ex, zmu, cls, fo)(h.clone())
    from jsp import interv

    sel = attn.nonzero()
    hh = h[sel[:, 0], sel[:, 1]]
    z = ops.readout(hh, 30)
    z[:, ~ops.valid] = float("-inf")
    z.scatter_(1, ex[sel[:, 0], sel[:, 1]], float("-inf"))
    ids = z.topk(10, dim=-1).indices
    want_h = hh - interv._remove_span(hh, ops.atoms(30, ids.reshape(-1)).reshape(ids.shape[0], 10, -1))
    check("Z operator = h - P_A h, A = the top-10 lens atoms with the skip set excluded", float((hz[sel[:, 0], sel[:, 1]] - want_h).abs().max()) < 1e-3,
          f"{float((hz[sel[:, 0], sel[:, 1]] - want_h).abs().max()):.2e}")
    # prompts of a handful of items, every reader
    print("\n== Prompts of every reader, smoke items", nk[:3])
    for sn in sets:
        for j, rw in enumerate(A[sn]["rows"]):
            if rw["item"] in nk[:3] or (sn in ("w2h",) and rw["item"] in nh[:2]):
                print(f"-- {sn} {rw}\n{A[sn]['prompts'][j]}")
    # analysis on the tiny result
    (out / "smoke.json").write_text(json.dumps(r))
    L, o = AN.analyse(r, b20, b25, items, "smoke")
    print("\n".join(L))
    check("analysis runs on the smoke result and gives three labels and the credence", all(k in o["readings"] for k in ("reading1", "reading2", "reading3", "credence_K")))
    print(f"\n{len(fails)} failure(s): {fails}" if fails else "\nALL PASS")


if __name__ == "__main__":
    main()
