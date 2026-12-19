"""CPU end-to-end test of experiments/lw600/run20_chatmu.py. No GPU, no Modal, nothing is spawned.

A tiny random model with Qwen3.6-27B's architecture (qwen3_5_text, 64 layers, hidden size 64) and the real Qwen3.6-27B tokenizer and chat
template, a random fake J-lens (one D x D Jacobian per layer), the real item files and the real 300-text pick (smoke sizes: 9 texts, Run
5's 12 smoke items, 2 two-step items per task). The two containers of the launch (parts B and C, tags _B and _C) run every arm through
the real harness function _run20, with each band shrunk to its first, middle and last layer so that the 248k-token readouts stay fast on
a CPU. Then:
  checks on the result (every arm and readout present, lesion arms on the kept items only, generation lengths and stop reasons, text
  flips in both formats, the LL k match, readout-safe exemption stats, removed norms);
  determinism of the anchor: a second run with only clean and jin|29-59|k10|raw reproduces the first run's jin raw outputs exactly
  (the arm does not depend on which arms ran before it, as the bit-identity check against Run 19a needs);
  the LL k search: with the tolerance forced to ~0, several k are evaluated and the closest to J10 chat's subset flip is kept and used;
  the hard stop: a run with t_hard 0 skips every readout and logs it;
  run20_analyze.py on the two container files (smoke stage, merged, its own results directory).
Needs torch, transformers 5.23, numpy, scipy, wordfreq and huggingface_hub (the tiny model is built once from Qwen3.6-27B's config and
tokenizer files).  usage: python3 experiments/lw600/run20_cputest.py [--tiny /tmp/r20_tiny] [--out /tmp/r20_cpu]
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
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


def build_tiny(out: str) -> None:
    import shutil

    import torch
    import transformers
    from huggingface_hub import hf_hub_download

    os.makedirs(out, exist_ok=True)
    full = json.load(open(hf_hub_download("Qwen/Qwen3.6-27B", "config.json")))
    tc = dict(full["text_config"])
    tc.update({"hidden_size": 64, "intermediate_size": 128, "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 32,
               "linear_num_key_heads": 2, "linear_num_value_heads": 2, "linear_key_head_dim": 16, "linear_value_head_dim": 16,
               "mtp_num_hidden_layers": 0, "max_position_embeddings": 4096})
    torch.manual_seed(0)
    model = transformers.AutoModelForCausalLM.from_config(transformers.AutoConfig.for_model(**tc))
    model.save_pretrained(out)
    for f in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "vocab.json", "merges.txt", "generation_config.json"):
        try:
            shutil.copy(hf_hub_download("Qwen/Qwen3.6-27B", f), os.path.join(out, f))
        except Exception as e:  # noqa: BLE001
            print("skip", f, repr(e)[:100])


class _Vol:
    def reload(self):
        pass

    def commit(self):
        pass


def main() -> None:
    tiny = _opt("--tiny", "/tmp/r20_tiny")
    out = Path(_opt("--out", "/tmp/r20_cpu"))
    if not (Path(tiny) / "model.safetensors").exists():
        build_tiny(tiny)
    out.mkdir(parents=True, exist_ok=True)
    sys.path[:0] = [str(HERE), str(SRC)]
    sys.modules["modal"] = None  # the harness's Modal block is skipped
    import torch

    import jsp.lm as JL
    import run20_chatmu as R20

    sys.modules.pop("modal", None)
    torch.manual_seed(0)
    R2, R4, R5, R9C, R9D, LLOP = R20._mods()
    # ---------------------------------------------------------------- patches: paths, small bands, CPU model, fake lens
    R20.PATHS.update({"items": str(WS / R20.ITEMS_REL), "fict": str(WS / R20.FICT_REL), "th": str(WS / R20.TH_REL), "th_keep": str(WS / R20.TH_KEEP_REL),
                      "pool": str(WS / R20.POOL_REL), "results": str(out / "vol")})
    small = {}
    for key, v in R20.BANDS.items():
        lo, hi = v[0], v[-1]
        small[key] = sorted({lo, (lo + hi) // 2, hi})
    R20.BANDS.clear()
    R20.BANDS.update(small)
    R20.LAYERS[:] = sorted({l for v in R20.BANDS.values() for l in v})
    R2.MODELS["qwen27"] = dict(R2.MODELS["qwen27"], model_id=tiny, band=list(R20.BANDS["29-59"]))
    orig_lm = JL.LM

    def cpu_lm(model_id, *a, **k):
        return orig_lm(model_id, device="cpu", dtype=torch.float32)

    JL.LM = cpu_lm
    D = 64
    g = torch.Generator().manual_seed(1)
    jac = {l: (torch.eye(D) + 0.5 * torch.randn(D, D, generator=g) / D**0.5).float() for l in range(63)}
    R2._load_lens = lambda *a, **k: (types.SimpleNamespace(jacobians=jac, source_layers=sorted(jac)), "fake-lens")
    items = json.load(open(R20.PATHS["items"]))["items"]
    sm = R5.smoke_idx(len(items))
    hard = [[i, w] for i, w in zip(sm[:6], ["table", "river", "candle", "piano", "garden", "window"])]
    keep = sm[1:]
    base = {"t_max": 1e9, "t_hard": 1e9, "hard": hard, "keep_items": keep, "text_smoke_n": 9, "smoke_th": 2, "ll_evals": 3, "load_kill": 600}
    RES = {}
    t0 = time.time()
    RES["B"] = R20._run20("qwen27", "smoke", dict(base, tag="_B", parts="B"), _Vol(), _Vol())
    print(f"part B run {time.time() - t0:.0f}s", flush=True)
    t0 = time.time()  # as the launch: the two-step container takes the naming container's LL k and skips the text damage it measured
    RES["C"] = R20._run20("qwen27", "smoke", dict(base, tag="_C", parts="C", ll_k=RES["B"]["ll"]["k"], text_skip=list(R20.TEXT_SKIP_C)), _Vol(), _Vol())
    print(f"part C run {time.time() - t0:.0f}s", flush=True)
    rB, rC = RES["B"], RES["C"]
    # ---------------------------------------------------------------- checks
    check("B container arms in ORDER_B", rB["arms"] == R20.ORDER_B and not rB["skipped"], f"{rB['arms']} skipped {rB['skipped']}")
    check("C container arms in ORDER_C", rC["arms"] == R20.ORDER_C and not rC["skipped"], f"{rC['arms']} skipped {rC['skipped']}")
    check("results saved on the volume paths", all((out / "vol" / "lw600" / "run20" / "qwen27" / f"smoke_{p_}" / "results.json").exists() for p_ in "BC"))
    check("B container has no two-step sets, C no naming sets", not rB["th"] and not rC["anomia"])
    A, TH = rB["anomia"], rC["th"]
    nB = {sn: len(v["rows"]) for sn, v in A.items()}
    for n in R20.ORDER_B:
        okb = all(n in A[sn]["conds"] for sn in R20.B_SETS)
        check(f"B readouts {n}", okb)
        if okb:
            cnt = {sn: len(A[sn]["conds"][n]) for sn in R20.B_SETS}
            want = {sn: (nB[sn] if n == "clean" else len(A[sn]["les_idx"])) for sn in R20.B_SETS}
            check(f"B prompt counts {n}", cnt == want, f"{cnt} vs {want}")
            check(f"a_name fields {n}", all({"text", "correct", "zipf", "margin", "first"} <= set(o) for o in A["a_name"]["conds"][n].values()))
    for n in R20.ORDER_C:
        okc = all(n in TH[sn]["conds"] for sn in ("th_state", "th_cue", "th_brname", "th_ab", "th_brab"))
        check(f"C readouts {n}", okc)
        if okc:
            st = TH["th_state"]["conds"][n]
            check(f"state rows {n}", len(st) == len(TH["th_state"]["rows"]) and all(o["n_new"] <= R20.STATE_MAX and o["stop"] in ("eos", "done", "max")
                                                                                 for o in st.values()))
            check(f"state step-0 fields {n}", all({"top", "p_nl", "p_think", "rank", "lodds", "text_raw", "zipf"} <= set(o) for o in st.values()))
            check(f"ab both orders {n}", len(TH["th_ab"]["conds"][n]) == 2 * len(rC["th_items"]["ids"]))
    check("C skips the text damage measured by B", all(n not in rC["text"] for n in R20.TEXT_SKIP_C) and all(n in rB["text"] for n in R20.TEXT_SKIP_C))
    for res in (rB, rC):
        for n in res["arms"]:
            if n == "clean" or (res is rC and n in R20.TEXT_SKIP_C):
                continue
            t = res["text"].get(n, {})
            own = "chat" if R20.SPEC[n]["mu"] == "chat" else "raw"
            oth = "raw" if own == "chat" else "chat"
            ok_ = (t.get("own") == own and 0 <= t[own]["flip"] <= 1 and len(t[own]["agree"]) == res["text_meta"]["n"]
                   and t[oth].get("subset_only") and len(t[oth]["agree"]) == res["text_meta"]["n_sub"])
            check(f"text flips {res['tag']} {n}", bool(ok_), str({f: round(t.get(f, {}).get("flip", -1), 4) for f in ("raw", "chat")}))
            check(f"removed norm {res['tag']} {n}", all(v is not None and v > 0 for v in res["removed"][n].values()))
    st = TH["th_state"]["conds"]["clean"]
    print("  clean state stops", [o["stop"] for o in st.values()], "n_new", [o["n_new"] for o in st.values()])
    print("  example clean state outputs", [o["text_raw"][:40] for o in list(st.values())[:3]])
    ll = rB["ll"]
    check("LL k matched on the chat-wrapped texts (B)", ll.get("match_on") == "chat" and isinstance(ll.get("k"), int) and ll.get("grid"), json.dumps(ll)[:300])
    check("LL arm spec carries the matched k (B)", rB["arm_specs"][R20.LL_ARM]["k"] == ll["k"])
    check("C uses B's LL k without a search", rC["ll"].get("fixed_from_cfg") and rC["ll"]["k"] == ll["k"] and rC["arm_specs"][R20.LL_ARM]["k"] == ll["k"])
    check("readout-safe exemption stats (29-59 and 24-59)", all(set(rB["exempt"].get(n, {})) == set(R20.B_SETS) for n in ("rs|29-59|k10|chat", "rs|24-59|k10|chat")))
    check("means at layers 16-59 logged", rB["means"]["n_texts"] == 9 and "16" in rB["means"]["chat_vs_raw_rel"] and "29" in rB["means"]["chat_vs_raw_rel"])
    check("chat first class differs from raw", rB["means"]["chat_vs_raw_rel"]["29"][0] > 0.01, str(rB["means"]["chat_vs_raw_rel"]["29"]))
    check("th items", rC["th_items"]["tasks"] == ["twohop"] * 2 + ["analogy"] * 2 + ["singlehop"] * 2)
    check("cue rows have cues", all(r["cue"] for r in TH["th_cue"]["rows"]))
    check("bridge rows are twohop", all(rC["th_items"]["tasks"][r["item"]] == "twohop" for r in TH["th_brname"]["rows"]))
    check("C readouts in the planned order", list(rC["seconds"]["clean"])[:5] == ["th_state", "th_ab", "th_cue", "th_brab", "th_brname"],
          str(list(rC["seconds"]["clean"])))
    (out / "res" / "run20_parts").mkdir(parents=True, exist_ok=True)
    for part in ("B", "C"):
        (out / "res" / "run20_parts" / f"qwen27_smoke_{part}.json").write_text(json.dumps(RES[part]))
    res = rB
    # ---------------------------------------------------------------- determinism of the anchor
    cfg2 = dict(base, tag="_det", parts="B", arms=["clean", "jin|29-59|k10|raw"])
    res2 = R20._run20("qwen27", "smoke", cfg2, _Vol(), _Vol())
    a_ = "jin|29-59|k10|raw"
    same = all(res2["anomia"][sn]["conds"][a_] == res["anomia"][sn]["conds"][a_] for sn in R20.B_SETS)
    check("anchor jin raw reproduces exactly without the other arms", same)
    check("anchor text flips reproduce", res2["text"][a_]["raw"]["flip"] == res["text"][a_]["raw"]["flip"])
    # ---------------------------------------------------------------- LL k search path (tolerance forced to ~0, readouts skipped)
    tol = R20.LL_TOL
    R20.LL_TOL = 1e-9
    res4 = R20._run20("qwen27", "smoke", dict(base, tag="_llsearch", parts="B", arms=["clean", R20.J_CHAT, R20.LL_ARM], t_hard=0.0), _Vol(), _Vol())
    R20.LL_TOL = tol
    g4 = res4["ll"]["grid"]
    tgt = res4["ll"]["target_sub_flip"]
    check("LL k search evaluates several k and keeps the closest", len(g4) >= 2 and res4["ll"]["k"] == min((int(k_) for k_ in g4), key=lambda k_: abs(g4[str(k_)]["flip"] - tgt)),
          json.dumps(res4["ll"])[:400])
    check("LL text uses the searched k", res4["arm_specs"][R20.LL_ARM]["k"] == res4["ll"]["k"] and R20.LL_ARM in res4["text"])
    # ---------------------------------------------------------------- hard stop
    cfg3 = dict(base, tag="_hard", parts="C", arms=["clean", "dis|29-59|kd2|chat"], t_hard=0.0)
    res3 = R20._run20("qwen27", "smoke", cfg3, _Vol(), _Vol())
    check("t_hard skips every readout", len(res3["skipped"]) == 2 * 5 and not any(res3["th"][sn]["conds"] for sn in res3["th"]), str(res3["skipped"][:3]))
    # ---------------------------------------------------------------- analysis on the smoke result
    an = HERE / "run20_analyze.py"
    if an.exists():
        r = subprocess.run([sys.executable, str(an), "smoke", "--res", str(out / "res")], capture_output=True, text=True)
        print(r.stderr[-3000:])
        print(r.stdout[-6000:])
        check("run20_analyze.py smoke", r.returncode == 0, r.stderr[-2000:])
        for f in ("run20_smoke_summary.txt", "run20_smoke_summary.json", "run20_smoke_plot.json"):
            check(f"analysis wrote {f}", (out / "res" / f).exists())
    else:
        check("run20_analyze.py exists", False)
    print(f"{len(fails)} failures", flush=True)
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
