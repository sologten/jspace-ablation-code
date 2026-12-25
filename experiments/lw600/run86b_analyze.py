"""Analysis of Run 86's addendum 1 (LW600_prereg_run86_addendum1.md). Reads results/lw600/run86_parts/qwenB_run.json, or the file given.
Prints the checks first and stops if one fails. Writes results/lw600/run86b_summary.txt. The scoring, shares and intervals are run86_analyze.py's.
usage: python3 experiments/lw600/run86b_analyze.py [FILE]
"""
import json
import sys
from pathlib import Path

import numpy as np

import run86_analyze as A

FILE = Path(sys.argv[1]) if len(sys.argv) > 1 else A.RES / "run86_parts" / "qwenB_run.json"
TEN, ONE = ("mean", "zero", "random"), ("mean_spare1", "zero_spare1", "random_spare1")
NAME = dict(A.NAMES, mean_spare1="ablated, one token spared", zero_spare1="zero reset, one token spared", random_spare1="random, one token spared")
lines, ok = [], True


def say(x=""):
    lines.append(x)
    print(x)


d = json.loads(FILE.read_text())
S = {n: A.Set(s, n) for n, s in d["sets"].items()}
say(f"{d['model_id']}, layers {d['band'][0]}-{d['band'][1]}, {d['wall_s'] / 60:.1f} min, errors {list(d['errors'])}, skipped {d['skipped']}")
say("\nCHECKS")
for a, then in (("intact", 40), ("mean", 38), ("zero", 38)):
    n = int(S["sums"].right[a].sum())
    ok &= abs(n - then) <= A.TOL
    say(f"  {'ok  ' if abs(n - then) <= A.TOL else 'FAIL'} the post's 40 sums, {a}: {n} (Run 79: {then})")
ok &= d["edit_check"]["ok"]
say(f"  {'ok  ' if d['edit_check']['ok'] else 'FAIL'} the edits equal the library's and the earlier code's")
O, base = S["one"], np.array([S["one"].right["intact"][S["one"].steps == k].sum() for k in (1, 2, 3)]).astype(int)
say(f"  {'ok  ' if base.min() >= 48 else 'FAIL'} one-digit sums, intact: {base.tolist()} of 60 with 1/2/3 operations (at least 48)")
if not ok:
    raise SystemExit("a check failed: stop here")
idx = A.draws(60)
G = {a: np.stack([v[O.steps == k] for k in (1, 2, 3)]) for a, v in O.right.items()}  # operations x sums
say("\nONE-DIGIT SUMS, right of 60 with 1 / 2 / 3 operations" + ("" if base.min() >= 48 else "   [intact score under the floor, not read]"))
for a, g in G.items():
    say(f"  {NAME[a]:32s} {'  /  '.join(f'{int(x):3d}' for x in g.sum(1))}   edit size {d['sets']['one']['sizes'][a] or 0:.3f}")
for arms in (TEN, ONE):
    for a in arms[:2]:
        i, x, r = G["intact"], G[a], G[arms[2]]
        s = x[2].sum() / i[2].sum()
        sb = x[2][idx].sum(1) / np.maximum(i[2][idx].sum(1), 1)
        e = r[2] - x[2]
        eb = e[idx].sum(1)
        spec = e.sum() >= A.SPEC * i[2].sum() and np.quantile(eb, 0.025) > 0
        m = (i[2] - x[2]) - (i[0] - x[0])
        mb = m[idx].sum(1)
        more = "MORE STEPS, MORE LOSS" if m.sum() >= A.MORE and np.quantile(mb, 0.025) > 0 else "THE SAME AT EVERY DEPTH" if m.sum() < A.MORE and np.quantile(mb, 0.025) <= 0 <= np.quantile(mb, 0.975) else "UNCLEAR"
        q = lambda v: [round(float(z), 2) for z in np.quantile(v, (0.025, 0.975))]  # noqa: E731
        lev = "HOLDS" if s >= A.HOLDS else "COLLAPSES" if s < A.COLLAPSE else "FALLS PARTLY"
        say(f"  -> {NAME[a]}: keeps {s:.2f} {q(sb)} at three operations: {lev}. Random minus this arm {int(e.sum())} {q(eb)}: {'SPECIFIC' if spec else 'NOT SPECIFIC'}. Loss at three minus one {int(m.sum())} {q(mb)}: {more}")
say("\nTHE POST'S 40 SUMS (two-digit hidden result)")
for a, v in S["sums"].right.items():
    say(f"  {NAME[a]:32s} {int(v.sum()):3d} of 40   edit size {d['sets']['sums']['sizes'][a] or 0:.3f}")
say("\nWRONG ANSWERS ON THE FULL ONE-DIGIT SUMS (no rule)")
for a in G:
    c = {}
    for j, r in enumerate(O.rows):
        if r["steps"] == 3 and not O.right[a][j]:
            v = O.d["arms"][a][str(j)]["value"]
            k = "first result" if v == r["results"][0] else "second result" if v == r["results"][1] else "a number of the question" if v in r["written"] else "no number" if v is None else "another number"
            c[k] = c.get(k, 0) + 1
    say(f"  {NAME[a]:32s} {c}")
say("\nARE THE HIDDEN RESULTS AMONG THE TEN VECTORS THE EDIT REMOVES? Intact model, full one-digit sums, layers x positions with the digit among the ten")
R = [(r, x) for r, x in zip(O.rows, d["sets"]["one"]["in_space"]) if r["steps"] == 3]
say(f"  digits among the ten spared tokens at the last position: {np.mean([x['digits_spared_at_the_end'] for _, x in R]):.1f} of 10 on average")
for key, nm in (("spare10", "ten tokens spared"), ("spare1", "one token spared")):
    for part, pn in (("before_last", "from the bracket to the token before the last"), ("last", "last token")):
        def tell(pick):
            v = [[x[key][part][g] for g in pick(r)] for r, x in R]
            return f"{np.mean([any(z > 0 for z in y) for y in v]):.0%} of sums, {np.mean([np.mean(y) for y in v]):.2f} cells"

        none = lambda r: [g for g in range(1, 10) if g not in r["written"] and g not in r["results"]]  # noqa: E731
        one_other = lambda r: none(r)[:1]  # noqa: E731
        say(f"  {nm}, {pn}: first result {tell(lambda r: r['results'][:1])}; second {tell(lambda r: r['results'][1:2])}; answer {tell(lambda r: r['results'][2:])}; "
            f"one digit that is neither written nor a result {tell(one_other)}; all such digits, mean cells {np.mean([np.mean([x[key][part][g] for g in none(r)]) for r, x in R]):.2f}")
(A.RES / "run86b_summary.txt").write_text("\n".join(lines) + "\n") if len(sys.argv) < 2 else None
