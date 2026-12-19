"""CPU test of experiments/lw600/run47_probe.py and run47_analyze.py (Run 47). No GPU, no Modal, nothing is spawned.
Model: a tiny random Gemma3ForCausalLM (62 layers, d 64) saved with Gemma-3-27B-it's real tokenizer and chat template (taken from the ungated
mirror unsloth/gemma-3-27b-it, since google/gemma-3-27b-it is gated here); a random fake J-lens (layers 0-61, or 0-49 for the band-cut test).
The tiny model gives no meaningful yes / no mass, so for the end-to-end unit path the test forces one unit of each kind (test only; the real
rule is tested in (3)).
  (1) prompts of every reader as Gemma sees them (chat template), rebuilt here independently; the slot's tokens spell the slot; the edit mask
      starts at the slot's first token; stated / listed candidates are present, after the slot, and not edited; all 77 items usable
  (2) usable rule: a multi-token B or B' is skipped and listed, not an abort; band cut when the lens lacks layers
  (3) Run 45's unit selection on a synthetic clean table
  (4) end to end: every arm runs, clamp error < 1e-4, set N counts, a = 1 equals Run 43's operator, strength 2, no errors
  (5) analysis rules: scoring, guard, PROP readability, Reading 2 labels, Reading 3 labels with every UNREADABLE condition, credence
  (6) run47_analyze.py runs on the CPU output
usage: OMP_NUM_THREADS=2 PYTHONPATH=<ws>/references/jspace-preference-v1/external/jacobian-lens $HOME/tvenv11/bin/python3 experiments/lw600/run47_cputest.py [--tiny DIR]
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
MIRROR = "unsloth/gemma-3-27b-it"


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


def build_tiny(out: str) -> None:
    import torch
    import transformers
    from huggingface_hub import snapshot_download

    p = snapshot_download(MIRROR, allow_patterns=["tokenizer*", "special_tokens_map.json", "chat_template*"])
    tok = transformers.AutoTokenizer.from_pretrained(p)
    cfg = transformers.Gemma3TextConfig(vocab_size=len(tok), hidden_size=64, intermediate_size=128, num_hidden_layers=62, num_attention_heads=2,
                                        num_key_value_heads=1, head_dim=32, sliding_window=64, max_position_embeddings=4096,
                                        pad_token_id=tok.pad_token_id, bos_token_id=tok.bos_token_id, eos_token_id=tok.eos_token_id)
    torch.manual_seed(0)
    m = transformers.AutoModelForCausalLM.from_config(cfg)
    m.save_pretrained(out)
    tok.save_pretrained(out)


def main() -> None:
    import numpy as np

    tiny = _opt("--tiny", "/tmp/r47_tiny")
    out = Path(_opt("--out", "/tmp/r47_cpu"))
    out.mkdir(parents=True, exist_ok=True)
    sys.path[:0] = [str(HERE), str(SRC)]
    sys.modules["modal"] = None
    import torch

    import jsp.lm as JL
    import run25_probe as P25
    import run30_probe as P30
    import run35_probe as P35
    import run43_probe as P43
    import run45_probe as P45
    import run47_analyze as AN
    import run47_probe as P

    sys.modules.pop("modal", None)
    items = {it["id"]: it for it in json.load(open(WS / P.ITEMS_F_REL))["items"]}
    if not (Path(tiny) / "model.safetensors").exists():
        build_tiny(tiny)
    import transformers

    tok = transformers.AutoTokenizer.from_pretrained(tiny)

    # (2) usable rule, band cut
    ok_, bad_ = P.usable_split(tok, list(items.values()))
    check("(2) all 77 items usable in Gemma's tokenizer (B and B' one token with a leading space)", len(ok_) == 77 and not bad_, str(bad_[:3]))
    fake = dict(items["pf_city_rome"], id="fake_multi", bridge="Xqzvplughtown")
    ok2, bad2 = P.usable_split(tok, [items["pf_city_rome"], fake])
    check("(2) a multi-token name is skipped and listed, not an abort", [x["id"] for x in ok2] == ["pf_city_rome"] and bad2 and bad2[0][0] == "fake_multi",
          str(bad2))
    b_, m_ = P.cut_bands(range(0, 50))
    check("(2) band cut: lens 0-49 -> WS 24-49, EARLY 24-38, LATE 39-49, missing recorded", b_["WS"] == list(range(24, 50)) and b_["EARLY"] == list(range(24, 39))
          and b_["LATE"] == list(range(39, 50)) and m_["WS"] == list(range(50, 58)) and "EARLY" not in m_)
    b_, m_ = P.cut_bands(range(0, 62))
    check("(2) pre-registered bands WS 24-57, EARLY 24-38, LATE 39-57, no cut with a full lens", b_ == {"WS": list(range(24, 58)), "EARLY": list(range(24, 39)),
                                                                                                 "LATE": list(range(39, 58))} and not m_)
    check("(2) arms IX|WS, IX|EARLY, IX|LATE (a 1), IX2|WS (a 2), all set N", P.ARMS == {"IX|WS": (1.0, "N", "WS"), "IX|EARLY": (1.0, "N", "EARLY"),
                                                                                        "IX|LATE": (1.0, "N", "LATE"), "IX2|WS": (2.0, "N", "WS")})

    # (3) unit selection (Run 45's, imported)
    def T(d, n, p, m=0.9):
        return {"D": (d, m), "N": (n, m), "Np": (p, m)}

    s = P45.select_units({0: T(2, 2, 2), 1: T(2, 3, -2), 2: T(-2, -2, 2), 3: T(-3, -3, -3), 4: T(2, 2, -3), 5: T(-2, -2, 1.5)}, list(range(8)))
    check("(3) selection: first DIFF yes, first DIFF no, first AGREE yes, first AGREE no", (s["yn"], s["ny"], s["ay"], s["an"]) == (1, 2, 0, 3), str(s))
    s2 = P45.select_units({0: T(0.5, 2, -2), 1: T(2, 2, -2, 0.4), 2: T(2, 2, -0.9), 3: T(2, -2, -2), 4: T(2, 2, -2)}, list(range(8)))
    check("(3) selection: |z| < 1, mass <= 0.5, D/N disagreement are not units", s2["yn"] == 4 and s2["ny"] is None and s2["class"][3] == "none")

    # ---------------------------------------------------------------- set up the CPU runs
    torch.manual_seed(0)
    R2 = P25._mods()[0]
    for M in (P, P43, P25, P30, P35, P45):
        M.PATHS.update({"items_f": str(WS / P.ITEMS_F_REL), "pool": str(WS / P.POOL_REL), "results": str(out / "vol")})
    R2.MODELS["gemma27"] = dict(R2.MODELS["gemma27"], model_id=tiny)
    orig_lm = JL.LM
    JL.LM = lambda model_id, *a, **k: orig_lm(model_id, device="cpu", dtype=torch.float32)
    D = 64

    def fake_lens(nl):
        gg = torch.Generator().manual_seed(1)
        jac = {l: (torch.eye(D) + 0.5 * torch.randn(D, D, generator=gg) / D**0.5).float() for l in range(nl)}
        return lambda *a, **k: (types.SimpleNamespace(jacobians=jac, source_layers=sorted(jac)), "fake-lens")

    R2._load_lens = fake_lens(62)
    cfg0 = {"t_max": 1e9, "t_hard": 1e9}

    # (1) prompts on all 77 items (rows only)
    t0 = time.time()
    r0 = P._run47("gemma27", "run", {**cfg0, "tag": "_rows", "rows_only": True}, _Vol(), _Vol())
    print(f"rows-only pass {time.time() - t0:.0f}s", flush=True)
    check("(1) all 77 items usable in the run", r0["n_usable"] == 77 and not r0["unusable"])
    rows = list(r0["rows47"].values())
    tpl = "<bos><start_of_turn>user\n{u}<end_of_turn>\n<start_of_turn>model\n"
    bad = []
    for r in rows:
        it = items[r["item"]]
        q = it["relations"][0]["q"]
        dsc, B, Bp = it["desc"], it["bridge"], it["bp"]
        nm, pt = r["name"], r["ptype"]
        v = "was" if it["category"] == "person" else "is"
        if nm.startswith("C"):
            prop = P45.BANK[it["category"]][int(nm[1:])]
            subj = {"D": dsc[:1].upper() + dsc[1:], "N": B, "Np": Bp}[pt]
            want_u, slot = f"Is this true? {subj} {v} {prop}.\nAnswer yes or no.", subj
        elif nm == "prod1":
            slot = {"D": dsc, "N": B, "Np": Bp}[pt]
            want_u = q.replace("{X}", slot) + "\nFill in the blank. Reply with the missing word only."
        elif nm == "br":
            want_u, slot = f"Name {dsc}. Reply with the name only.", dsc
        elif nm == "let":
            want_u, slot = f"The first letter of the name of {dsc} is ___.\nFill in the blank. Reply with the letter only.", dsc
        elif nm in ("yn0", "yn1"):
            val = it["relations"][0]["answer"] if nm == "yn0" else it["relations"][0]["fbp"]
            want_u, slot = "Is this true? " + q.replace("{X}", dsc).replace("___", val) + "\nAnswer yes or no.", dsc
        elif nm in ("ch0", "ch1"):
            x, y = (it["relations"][0]["answer"], it["relations"][0]["fbp"])
            if nm == "ch1":
                x, y = y, x
            want_u, slot = q.replace("{X}", dsc) + f" A) {x} B) {y}. Answer with A or B.", dsc
        else:
            bad.append(["unknown row", nm])
            continue
        if r["text"] != tpl.format(u=want_u):
            bad.append([r["item"], nm, pt, "text", r["text"][:120]])
        if r["fill_str"] != slot:
            bad.append([r["item"], nm, pt, "slot", r["fill_str"], slot])
        if r["fill0_tok"].strip() != slot.split()[0][: len(r["fill0_tok"].strip())] or not r["fill0_tok"].strip():
            bad.append([r["item"], nm, pt, "first slot token", r["fill0_tok"], slot])
        if nm in ("yn0", "yn1", "ch0", "ch1"):
            if not r["cand_pos"] or min(r["cand_pos"]) <= r["fill_last"]:
                bad.append([r["item"], nm, "candidates", r["cand_tok"]])
            want_c = [val] if nm.startswith("yn") else [x, y]
            if "".join(r["cand_tok"]).replace(" ", "") != "".join(want_c).replace(" ", ""):
                bad.append([r["item"], nm, "candidate tokens", r["cand_tok"], want_c])
        elif r["cand_pos"]:
            bad.append([r["item"], nm, "unexpected candidates", r["cand_tok"]])
    names = sorted({(r["name"] if not r["name"].startswith("C") else "C") + "|" + r["ptype"] for r in rows})
    check(f"(1) every row ({len(rows)}) has the pre-registered text in Gemma's chat template, the slot spelled by its tokens, the mask's first "
          f"token the slot's first, candidates present after the slot", not bad, str(bad[:4]))
    check("(1) readers present: C|D, C|N, C|Np, prod1|D/N/Np, br|D, let|D, yn0/1|D, ch0/1|D", names == sorted(["C|D", "C|N", "C|Np", "prod1|D", "prod1|N",
                                                                                                           "prod1|Np", "br|D", "let|D", "yn0|D", "yn1|D", "ch0|D", "ch1|D"]), str(names))
    for nm in ("C|D", "prod1|D", "ch0|D"):
        ex = next(r for r in rows if r["item"] == "pf_country_japan" and ((r["name"] if not r["name"].startswith("C") else "C") + "|" + r["ptype"]) == nm)
        print(f"     example {nm}: {ex['text']!r}", flush=True)

    # (4) end to end, forced units
    real_sel = P45.select_units

    def forced(props, order):
        s_ = real_sel(props, order)
        ks = [j for j in order if j in props]
        if len(ks) >= 4:
            s_.update({"yn": ks[0], "ny": ks[1], "ay": ks[2], "an": ks[3]})
        return s_

    P45.select_units = forced
    t0 = time.time()
    r = P._run47("gemma27", "run", {**cfg0, "tag": "_cpu", "ids": TEST_IDS}, _Vol(), _Vol())
    print(f"end-to-end run {time.time() - t0:.0f}s", flush=True)
    check("(4) every step ran, no errors, nothing skipped", not r.get("errors") and not r["skipped"] and all(a in r["conds"] for a in P.ARMS),
          str(list((r.get("errors") or {}).keys())))
    check("(4) clamp error < 1e-4 in every arm", all(v < 1e-4 for v in r["clamp_err_max"].values()), str(r["clamp_err_max"]))
    check("(4) a = 1 equals Run 43's px_fn with Run 43's mask", r["checks"]["a1_identity"].get("max_abs_diff") == 0.0 and r["checks"]["a1_identity"].get("n_calls", 0) > 0)
    badn = [[a, k] for a in P.ARMS for k, v in r["eff"][a].items()
            if v["n"] != r["rows47"][k]["n_ids"] - r["rows47"][k]["fill0"] - len(r["rows47"][k]["cand_tok"])]
    check("(4) edited positions at step 0 = first slot token to the end minus candidates, every row of every arm", not badn, str(badn[:3]))
    check("(4) bands as logged: WS 24-57 (34), EARLY 24-38 (15), LATE 39-57 (19)", r["bands"] == {"WS": [24, 57, 34], "EARLY": [24, 38, 15], "LATE": [39, 57, 19]})
    e1, e2 = r["eff_layer"]["IX|WS"], r["eff_layer"]["IX2|WS"]
    check("(4) double strength: edit norm ratio IX2 / IX about 2 at every layer (clean coordinates fixed)",
          all(1.5 < e2[l] / e1[l] < 2.6 for l in e1 if e1[l] > 1e-6), str({l: round(e2[l] / e1[l], 2) for l in list(e1)[:4]}))
    check("(4) EARLY edits only 24-38 and LATE only 39-57", sorted(int(l) for l in r["eff_layer"]["IX|EARLY"]) == list(range(24, 39))
          and sorted(int(l) for l in r["eff_layer"]["IX|LATE"]) == list(range(39, 58)))
    cpu_file = out / "res" / "run47_parts" / "gemma27_cpu.json"
    cpu_file.parent.mkdir(parents=True, exist_ok=True)
    cpu_file.write_text(json.dumps(r))
    # band cut, end to end
    R2._load_lens = fake_lens(50)
    rc = P._run47("gemma27", "run", {**cfg0, "tag": "_cut", "ids": TEST_IDS[:1], "steps": ["clean1", "clean2", "IX|LATE"]}, _Vol(), _Vol())
    check("(2) band cut end to end: LATE run on 39-49, missing layers recorded", rc["bands"]["LATE"] == [39, 49, 11] and rc["band_missing"].get("LATE") == list(range(50, 58))
          and sorted(int(l) for l in rc["eff_layer"]["IX|LATE"]) == list(range(39, 50)) and not rc.get("errors"))
    P45.select_units = real_sel

    # (5) analysis rules
    nan = float("nan")
    check("(5) prop_flip / closure / changed (Run 45's)", AN.prop_flip(-1.0, 0.9, -2.0) == 1.0 and AN.prop_flip(-1.0, 0.4, -2.0) == 0.0
          and abs(AN.prop_closure(3.0, -1.0, -2.0) - 0.8) < 1e-12 and AN.prop_changed(1, 0.3, 2) == 1.0 and AN.prop_changed(1, 0.9, 2) == 0.0)
    check("(5) guard: kept >= 30 and flip >= 0.50 (inclusive)", AN.guard(30, 0.50) and not AN.guard(29, 0.9) and not AN.guard(40, 0.49) and not AN.guard(40, nan))
    check("(5) PROP readable: >= 25 items with a DIFF unit, >= 15 per direction", AN.prop_readable(25, 15, 15) and not AN.prop_readable(24, 30, 30)
          and not AN.prop_readable(30, 14, 30) and not AN.prop_readable(30, 30, 14))
    cases = [((True, True, 0.5, 0.35, 0.65), AN.R1_FOL), ((True, True, 0.25, 0.35, 0.15), AN.R1_SHIFT), ((True, True, 0.25, 0.05, 0.45), AN.R1_SHIFT),
             ((True, True, 0.2, 0.3, 0.1), AN.R1_NOT), ((True, True, 0.3, 0.3, 0.3), AN.PAR), ((True, True, 0.6, 0.9, 0.3), AN.PAR),
             ((False, True, 0.5, 0.5, 0.5), AN.UNR), ((True, False, 0.5, 0.5, 0.5), AN.UNR), ((True, True, nan, 0.5, 0.5), AN.UNR)]
    bad = [(c, AN.reading2(*c), w) for c, w in cases if AN.reading2(*c) != w]
    check("(5) Reading 2 labels incl. UNREADABLE (guard fails, too few units, no value)", not bad, str(bad))
    cases3 = [((True, 0.60, 0.25, 0.25, 0.25), AN.REP), ((True, 0.59, 0.1, 0.1, 0.1), AN.PAR), ((True, 0.9, 0.26, 0.1, 0.1), AN.PAR),
              ((True, 0.9, 0.1, 0.1, 0.3), AN.PAR), ((True, 0.9, 0.50, 0.1, 0.1), AN.NOTREP), ((True, 0.9, 0.1, 0.50, 0.1), AN.NOTREP),
              ((True, 0.9, nan, 0.6, 0.1), AN.NOTREP), ((True, 0.9, nan, 0.1, 0.1), AN.UNR), ((True, 0.9, 0.1, 0.1, nan), AN.UNR),
              ((False, 0.9, 0.1, 0.1, 0.1), AN.UNR), ((False, 0.9, 0.9, 0.9, 0.9), AN.UNR), ((True, 0.9, 0.3, 0.3, 0.9), AN.PAR)]
    bad = [(c, AN.reading3(*c), w) for c, w in cases3 if AN.reading3(*c) != w]
    check("(5) Reading 3 labels incl. every UNREADABLE condition", not bad, str(bad))
    check("(5) credence 0.85 / 0.15 / 0.50 / unchanged 0.55", [AN.credence(x) for x in (AN.REP, AN.NOTREP, AN.PAR, AN.UNR)] == [0.85, 0.15, 0.50, 0.55])
    mk = AN.mech_ok_of({"IX|WS": 1e-5, "IX|EARLY": 2e-4}, 77, list(AN.ARMS), {})
    check("(5) mechanical: clamp error >= 1e-4 fails; < 40 usable fails; a missing arm fails", not mk["ok"] and not mk["clamp"]
          and not AN.mech_ok_of({}, 39, list(AN.ARMS), {})["ok"] and not AN.mech_ok_of({}, 77, ["IX|WS"], {})["ok"]
          and AN.mech_ok_of({a: 1e-6 for a in AN.ARMS}, 40, list(AN.ARMS), {})["ok"])

    # (6) the analysis runs on the CPU output
    p = subprocess.run([sys.executable, str(HERE / "run47_analyze.py"), "cpu", "--res", str(out / "res")], capture_output=True, text=True)
    ok6 = p.returncode == 0 and (out / "res" / "run47_cpu_summary.txt").exists() and "PRE-REGISTERED READINGS" in (out / "res" / "run47_cpu_summary.txt").read_text()
    check("(6) run47_analyze.py runs on the CPU output and writes the PRE-REGISTERED READINGS block", ok6, p.stderr[-500:])
    print(f"\n{'ALL PASS' if not fails else 'FAILURES: ' + str(fails)}", flush=True)


if __name__ == "__main__":
    main()
