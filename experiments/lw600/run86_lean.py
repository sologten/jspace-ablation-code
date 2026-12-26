"""Why do ablated Gemma's three-step story picks fall? Splits every pick into the lead of the right answer and a lean towards A.
Counted after seeing the answers, so not part of any plan.
usage (workspace root): python3 experiments/lw600/run86_lean.py      reads the raw answers of Run 86, writes results/lw600/run86_lean.txt

z = log P(A) - log P(B). The right answer is A in order 0 and B in order 1, so for each question
  lead = (z0 - z1) / 2   how far the right answer is ahead with the lean cancelled
  lean = (z0 + z1) / 2   the pull towards A, whichever answer is listed there
and a question is right in both orders exactly when its lead is larger than its lean in either direction.
"""
import json
from pathlib import Path

import numpy as np

WS = Path(__file__).resolve().parents[2]
ARMS = {"intact": "intact", "mean": "mean reset (ablated)", "zero": "zero reset", "random": "random control"}
STEPS = (1, 2, 3)


def main():
    s = json.loads((WS / "results/lw600/run86_parts/gemmaA_run.json").read_text())["sets"]["picks"]
    ids = sorted({r["id"] for r in s["rows"]})
    at = {x: i for i, x in enumerate(ids)}
    steps = np.zeros(len(ids), int)
    z = {a: np.full((len(ids), 2), np.nan) for a in ARMS}
    ab = {a: np.full((len(ids), 2), np.nan) for a in ARMS}
    for j, r in enumerate(s["rows"]):
        steps[at[r["id"]]] = r["steps"]
        for a in ARMS:
            z[a][at[r["id"]], r["order"]] = s["arms"][a][str(j)]["z"]
            ab[a][at[r["id"]], r["order"]] = s["arms"][a][str(j)]["mass"]
    assert not any(np.isnan(v).any() for v in z.values()) and [int((steps == d).sum()) for d in STEPS] == [60, 60, 60]
    lead = {a: (v[:, 0] - v[:, 1]) / 2 for a, v in z.items()}
    lean = {a: (v[:, 0] + v[:, 1]) / 2 for a, v in z.items()}
    both = {a: (v[:, 0] > 0) & (v[:, 1] < 0) for a, v in z.items()}
    assert all((both[a] == (lead[a] > abs(lean[a]))).all() for a in ARMS)
    by = lambda x: " / ".join(f"{int(x[steps == d].sum()):2d}" for d in STEPS)
    av = lambda x: " / ".join(f"{x[steps == d].mean():5.1f}" for d in STEPS)
    out = ["GEMMA'S STORY PICKS, 60 questions at 1 / 2 / 3 steps, each asked in both option orders", ""]
    for a, n in ARMS.items():
        m = ~both[a] & (steps == 3)
        out += [f"{n}",
                f"  right in both orders (the planned score)       {by(both[a])}",
                f"  right with the lead added across the orders    {by(lead[a] > 0)}",
                f"  right when the right answer is A               {by(z[a][:, 0] > 0)}",
                f"  right when the right answer is B               {by(z[a][:, 1] < 0)}",
                f"  mean lead of the right answer                  {av(lead[a])}",
                f"  mean lean towards A                            {av(lean[a])}",
                f"  median probability on A or B together          {' / '.join(f'{np.median(ab[a][steps == d]):5.3f}' for d in STEPS)}",
                f"  three-step questions missed: {int(m.sum())}, of these A in both orders {int((m & (z[a] > 0).all(1)).sum())}, B in both {int((m & (z[a] < 0).all(1)).sum())}, "
                f"the wrong answer in both {int((m & (lead[a] < 0) & ~(z[a] > 0).all(1) & ~(z[a] < 0).all(1)).sum())}", ""]
    out += ["WHICH PART COSTS THE PICKS? Right in both orders if only one part had changed", ""]
    for a in ("mean", "zero", "random"):
        out += [f"{ARMS[a]}",
                f"  intact lead, intact lean                       {by(both['intact'])}",
                f"  intact lead, this arm's lean                   {by(lead['intact'] > abs(lean[a]))}",
                f"  this arm's lead, intact lean                   {by(lead[a] > abs(lean['intact']))}",
                f"  this arm's lead, the random control's lean     {by(lead[a] > abs(lean['random']))}",
                f"  this arm's lead, no lean                       {by(lead[a] > 0)}",
                f"  both, as measured                              {by(both[a])}", ""]
    rng = np.random.default_rng(86)
    out += ["LEAD LOST AGAINST THE INTACT MODEL, with 95% bootstrap intervals over questions", ""]
    for a in ("mean", "zero", "random"):
        d = {k: (lead["intact"] - lead[a])[steps == k] for k in STEPS}
        b = {k: rng.choice(v, (10_000, 60)).mean(1) for k, v in d.items()}
        ci = lambda v: f"[{np.percentile(v, 2.5):.1f}, {np.percentile(v, 97.5):.1f}]"
        out.append(f"{ARMS[a]:22s} " + " / ".join(f"{d[k].mean():.1f} {ci(b[k])}" for k in STEPS) + f"   three minus one {d[3].mean() - d[1].mean():.1f} {ci(b[3] - b[1])}")
    text = "\n".join(out) + "\n"
    (WS / "results/lw600/run86_lean.txt").write_text(text)
    print(text)


main()
