"""lw600 Run 79 analysis (experiments/lw600/run79_zero_incontext.py). The rules are those of LW600_prereg_run79.md.

usage: python3 experiments/lw600/run79_analyze.py [--file JSON] [--out PREFIX]
       defaults: results/lw600/run79_parts/qwen27_run.json, results/lw600/run79_summary (.txt and .json)
Prints the setup check first (intact and mean-reset scores against Runs 21 and 16, and the edit check) and stops there if it fails, before
anything about the zero or the random arm is computed. Then the scores of every arm, the readings and the numbers without a rule.
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
WS = HERE.parents[1]
sys.path.insert(0, str(HERE))
_modal = sys.modules.get("modal")
sys.modules["modal"] = None
import run16_mhanomia as R16  # noqa: E402
import run21_chain as R21  # noqa: E402

if _modal is None:
    sys.modules.pop("modal")
else:
    sys.modules["modal"] = _modal

RES = WS / "results" / "lw600"
ARMS = {"intact": ("clean", "clean"), "mean reset": ("jin|29-59|k10|chat", "jin|29-59"), "zero reset": ("zero|29-59|k10", "zero|29-59|k10"),
        "random": ("rand|29-59|k10", "rand|29-59|k10")}  # label: (arm on the stories, arm on the sums)
EXPECT = {"intact": (60, 60, 58), "mean reset": (59, 58, 55)}
TOL, SUMS_MEAN, SUMS_INTACT_MIN, EDIT_TOL = 2, 38, 39, 0.01
CUTS_STORY, CUTS_SUM, MORE, RECALL_HI, NB = (50, 24), (34, 17), 6, 0.34, 10_000
SIZE_THEN = {"stories": 0.0381, "sums": 0.0408}  # mean reset, Runs 21 and 16


def opt(name, default):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


class Stories:
    """right answers as arrays [60 stories, 3 depths], rescored from the saved texts with Run 21's scorer"""

    def __init__(self, d: dict):
        self.d = d
        byid = {it["id"]: it for it in json.load(open(WS / R21.ITEMS_REL))["items"]}
        self.items = [byid[i] for i in d["items"]["ids"]]
        self.sid = sorted({it["story_id"] for it in self.items})
        self.at = [(self.sid.index(it["story_id"]), it["depth"] - 1) for it in self.items]

    def grid(self, values) -> np.ndarray:
        g = np.full((len(self.sid), 3), np.nan)
        for (s, k), v in zip(self.at, values):
            g[s, k] = v
        return g

    def free(self, arm: str, field: str = "lenient") -> np.ndarray:
        c = self.d["sets"]["free"]["conds"][arm]
        out = []
        for n, it in enumerate(self.items):
            o, s = c[str(n)], R21.score_free(c[str(n)]["text_raw"], it)
            if any(s[f] != o[f] for f in ("lenient", "foil")):
                raise SystemExit(f"score differs from the saved one: {arm} {it['id']}")
            out.append(s[field])
        return self.grid(out)

    def pick(self, arm: str) -> np.ndarray:
        """the A/B pick is right in both orders"""
        c, z = self.d["sets"]["ab"]["conds"][arm], {}
        for j, r in enumerate(self.d["sets"]["ab"]["rows"]):
            z[(r["item"], r["order"])] = c[str(j)]["z"]
        return self.grid([z[(n, 0)] > 0 and z[(n, 1)] < 0 for n in range(len(self.items))])

    def texts(self, arm: str) -> dict:
        return {it["id"]: self.d["sets"]["free"]["conds"][arm][str(n)]["text_raw"] for n, it in enumerate(self.items)}


class Sums:
    def __init__(self, d: dict):
        self.d = d
        self.byid = {it["id"]: it for it in json.load(open(WS / R16.ITEMS_REL))["items"] if it["task"] == "arith"}
        self.ids = [i for i in d["kept"] if i in self.byid]
        self.pos = {i: d["kept"].index(i) for i in self.ids}

    def texts(self, arm: str) -> dict:
        return {i: self.d["conds"][arm]["prod"][str(self.pos[i])]["text"] for i in self.ids}

    def right(self, arm: str) -> dict:
        out = {}
        for i, t in self.texts(arm).items():
            s = R16.score_answer(t, self.byid[i]["answer"], self.byid[i]["accept"], "arith")
            if s["lenient"] != self.d["conds"][arm]["prod"][str(self.pos[i])]["lenient"]:
                raise SystemExit(f"score differs from the saved one: {arm} {i}")
            out[i] = s["lenient"]
        return out

    def own_pick(self, arm: str):
        """of the arm's own wrong answers: how often it picks the right one over its own in both orders"""
        z = {}
        for r in (self.d["conds"][arm].get("rec_own") or {}).values():
            z.setdefault(r["item"], {})[r["order"]] = r["z"]
        return sum(v[0] > 0 and v[1] < 0 for v in z.values()), len(z)


def three(g) -> list:
    return [int(x) for x in np.nansum(g, 0)]


def size(d, arm, key):
    return d["removed"][arm][key]


def agreement(now: dict, then: dict) -> str:
    ids = [i for i in now if i in then]
    return f"{sum(now[i].strip() == then[i].strip() for i in ids)} of {len(ids)} answers word for word the same"


def setup_check(d, S, A, say) -> bool:
    say("SETUP CHECK (intact and mean reset only; read before any zero-reset number)")
    old21 = Stories(json.load(open(RES / "run21_parts" / "qwen27_run.json")))
    old16 = Sums(json.load(open(RES / "run16_parts" / "qwen27_run.json")))
    ok = True

    def line(name, got, want, good):
        nonlocal ok
        ok &= bool(good)
        say(f"  {'ok  ' if good else 'FAIL'} {name}: {got} ({want})")

    for lab in ("intact", "mean reset"):
        a = ARMS[lab][0]
        n = three(S.free(a))
        line(f"stories, {lab}, right at 1/2/3 steps", n, f"Run 21: {list(EXPECT[lab])}, within {TOL} each; {agreement(S.texts(a), old21.texts(a))}",
             len(S.items) == 180 and all(abs(x - y) <= TOL for x, y in zip(n, EXPECT[lab])))
    for lab, want, good in (("intact", f"at least {SUMS_INTACT_MIN} of 40", lambda x: x >= SUMS_INTACT_MIN),
                            ("mean reset", f"Run 16: {SUMS_MEAN}, within {TOL}", lambda x: abs(x - SUMS_MEAN) <= TOL)):
        a = ARMS[lab][1]
        n = sum(A.right(a).values())
        line(f"sums, {lab}, right", n, f"{want}; {agreement(A.texts(a), old16.texts(a))}", len(d["sums"]["candidates"]) == 40 and good(n))
    ec = d["edit_check"]["layers"]
    for key, name in (("mean_code_at_zero", "zero edit against the mean-reset code with mean zero"), ("library_ablation", "zero edit against the library's ablation"),
                      ("random_length", "random edit's length against the zero edit's")):
        m = {l: v[key]["median"] for l, v in ec.items()}
        line(f"{name}, median relative difference", {l: float(f"{x:.1e}") for l, x in m.items()}, f"under {EDIT_TOL}", len(m) == 3 and max(m.values()) < EDIT_TOL)
    say(f"  mean reset's size now {size(S.d, ARMS['mean reset'][0], 'free'):.4f} on the stories and {size(A.d, ARMS['mean reset'][1], 'prod'):.4f} on the sums, "
        f"then {SIZE_THEN['stories']} (Run 21) and {SIZE_THEN['sums']} (Run 16, averaged over all five of its tasks)")
    say(f"  {'PASSED' if ok else 'FAILED'}")
    return ok


def band(n, cuts):
    return "HOLDS" if n >= cuts[0] else "FALLS PARTLY" if n >= cuts[1] else "COLLAPSES"


def main():
    f = Path(opt("--file", RES / "run79_parts" / "qwen27_run.json"))
    prefix = str(opt("--out", RES / "run79_summary"))
    d = json.load(open(f))
    S, A = Stories(d["stories"]), Sums(d["sums"])
    lines: list = []

    def say(x=""):
        print(x)
        lines.append(x)

    say(f"Run 79, {f.name}. {d['model_id']}, lens {d['lens_rev'][:8]}, layers {d['band']}, k {d['k']}, {d['wall_s'] / 60:.1f} min on {d['gpu']}\n")
    if not setup_check(d, S, A, say):
        raise SystemExit("\nStopped: the setup does not match. The zero-reset arm was not read. Find the cause first (LW600_prereg_run79.md).")

    # ------------------------------------------------------------------------------------------------ scores
    fr = {k: S.free(a[0]) for k, a in ARMS.items()}
    pk = {k: S.pick(a[0]) for k, a in ARMS.items()}
    foil = {k: S.free(a[0], "foil") for k, a in ARMS.items()}
    su = {k: A.right(a[1]) for k, a in ARMS.items()}
    say("\nSCORES                 story, right of 60 at        sums,        story picks right in both    wrong story answers that        edit size / activation")
    say("                       1     2     3 steps          right of 40  orders at 1/2/3 steps        name the other chain's answer   stories   sums")
    for k, a in ARMS.items():
        n, p, o = three(fr[k]), three(pk[k]), three(foil[k])
        sz = [size(S.d, a[0], "free"), size(A.d, a[1], "prod")]
        say(f"  {k:19s} {n[0]:3d}   {n[1]:3d}   {n[2]:3d}              {sum(su[k].values()):3d}          {p[0]:2d} / {p[1]:2d} / {p[2]:2d}                 "
            f"{o[0]:2d} / {o[1]:2d} / {o[2]:2d}                    " + "   ".join("  --  " if x is None else f"{x:.4f}" for x in sz))

    # ------------------------------------------------------------------------------------------------ readings
    rng = np.random.default_rng(79)
    ix = rng.integers(0, 60, (NB, 60))

    def ci(v):
        """95% interval of the total over stories; v one number per story"""
        return [float(x) for x in np.percentile(v[ix].sum(1), [2.5, 97.5])]

    I, Z, R = fr["intact"], fr["zero reset"], fr["random"]
    z3, zs = int(Z[:, 2].sum()), sum(su["zero reset"].values())
    story, sums = band(z3, CUTS_STORY), band(zs, CUTS_SUM)
    kept = (Z[:, 2][ix].sum(1) / I[:, 2][ix].sum(1))
    kept = [z3 / I[:, 2].sum(), *np.percentile(kept, [2.5, 97.5])]
    say(f"\nREADINGS\n  stories: {z3} of 60 three-step questions right under the zero reset -> {story} (holds from {CUTS_STORY[0]}, collapses below {CUTS_STORY[1]})")
    say(f"  sums: {zs} of 40 -> {sums} (holds from {CUTS_SUM[0]}, collapses below {CUTS_SUM[1]})")
    say(f"  three-step score kept, zero reset / intact: {kept[0]:.2f} [{kept[1]:.2f}, {kept[2]:.2f}]")
    loss = I - Z
    extra, eci = float((loss[:, 2] - loss[:, 0]).sum()), ci(loss[:, 2] - loss[:, 0])
    adv, aci = float((R[:, 2] - Z[:, 2]).sum()), ci(R[:, 2] - Z[:, 2])
    say(f"  loss (intact minus zero reset) at 1/2/3 steps {three(loss)}; EXTRA {extra:.0f} [{eci[0]:.0f}, {eci[1]:.0f}]")
    say(f"  random minus zero reset, three steps: {adv:.0f} [{aci[0]:.0f}, {aci[1]:.0f}]")
    steps = specific = None
    if story != "HOLDS":
        steps = "MORE STEPS, MORE LOSS" if extra >= MORE and eci[0] > 0 else "THE SAME AT EVERY DEPTH" if extra < MORE and eci[0] <= 0 <= eci[1] else "UNCLEAR"
        specific = "SPECIFIC" if adv >= MORE and aci[0] > 0 else "NOT SPECIFIC"
        say(f"  -> {steps}; {specific}")
        say(f"  'stories lose less than recall under the paper's version' may be added: {'yes' if kept[1] > RECALL_HI else 'no'} (needs the interval above {RECALL_HI})")
    else:
        say("  (the rules on steps and on the random arm apply only if the stories do not hold)")

    # ------------------------------------------------------------------------------------------------ without a rule
    say("\nWRONG ANSWERS")
    byid = {it["id"]: it for it in S.items}
    for k, a in ARMS.items():
        bad = [(i, t) for i, t in S.texts(a[0]).items() if not R21.score_free(t, byid[i])["lenient"]]
        say(f"  stories, {k}: " + ("; ".join(f"{i} {t.strip()[:40]!r} (answer {byid[i]['answer']}, other {byid[i]['foil']})" for i, t in bad) or "none"))
    for k, a in ARMS.items():
        bad = [(i, A.texts(a[1])[i]) for i, r in su[k].items() if not r]
        own = A.own_pick(a[1]) if k != "intact" else (0, 0)
        say(f"  sums, {k}: " + ("; ".join(f"{i} {t.strip()[:24]!r} (answer {A.byid[i]['answer']})" for i, t in bad) or "none")
            + (f". Picks the right answer over its own in both orders: {own[0]} of {own[1]}" if own[1] else ""))
    vocab = {w for it in S.items for w in R21.words(it["story"])}
    kinds = {}
    for k, a in ARMS.items():
        c = [S.d["sets"]["free"]["conds"][a[0]][str(n)] for n in range(len(S.items))]
        kinds[k] = dict(Counter(R21.fail_kind(o["text_raw"], False, o.get("zipf"), vocab) for o in c if not o["lenient"]))
    say(f"  kinds of wrong story answers (Run 21's fail_kind): {kinds}")
    out = {"file": f.name, "setup_check": True, "stories": {k: three(v) for k, v in fr.items()}, "story_picks": {k: three(v) for k, v in pk.items()},
           "other_chain": {k: three(v) for k, v in foil.items()}, "sums": {k: sum(v.values()) for k, v in su.items()}, "n_sums": len(A.ids),
           "edit_size": {k: {"stories": size(S.d, a[0], "free"), "sums": size(A.d, a[1], "prod")} for k, a in ARMS.items()}, "edit_check": d["edit_check"],
           "reading": {"stories": story, "sums": sums, "steps": steps, "random": specific}, "share_kept_3": [float(x) for x in kept],
           "extra": [extra, *eci], "random_minus_zero_3": [adv, *aci], "wrong_kinds": kinds, "wall_min": d["wall_s"] / 60}
    Path(prefix + ".txt").write_text("\n".join(lines) + "\n")
    Path(prefix + ".json").write_text(json.dumps(out, indent=1))
    print(f"\nwritten {prefix}.txt and .json")


if __name__ == "__main__":
    main()
