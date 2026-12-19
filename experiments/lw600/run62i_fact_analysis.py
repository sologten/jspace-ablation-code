"""Score Run 62i's first-token factual transplants and K/V restorations.

    python3 experiments/lw600/run62i_fact_analysis.py [path/to/raw.json]

Prints JSON. Positive margins and shifts favor the donor for either option
order. Bootstrap clusters keep a person's two directions together, and keep
all members of a given category/length donor cycle together.
"""

import json
import math
import sys
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np

DEFAULT = Path(__file__).resolve().parents[2] / "results/lw600/run62i/raw.json"
SEED, REPS = 6269, 10000
READERS = {"fact": (0,), "pick": (1, 2)}
BASES = ("full", "complement", "desc_full", "desc_complement")
SCOPES = ("", "all_", "prior_")


def validate(raw):
    assert raw["prefix_checked"] and raw["layers"][:2] == [27, 31]
    ids = set()
    for c in raw["cases"]:
        assert c["id"] not in ids
        ids.add(c["id"])
        assert [r["reader"] for r in c["rows"]] == ["fact", "pick0", "pick1"]
        assert c["rows"][1]["labels"] == c["rows"][2]["labels"][::-1]
        for r in c["rows"]:
            x, y = r["ids"]
            assert len(x) == len(y)
            changed = [i for i, (u, v) in enumerate(zip(x, y)) if u != v]
            p, q = r["desc_span"]
            assert p <= changed[0] <= changed[-1] < q < len(x)
            assert changed == r["pos"] and set(r["scores"]) == set(raw["arms"])
            a, b = r["labels"]
            assert a and b and not set(a).intersection(b)
            for code, margin, _, top in r["scores"].values():
                assert math.isfinite(margin)
                assert code == (0 if top in a else 1 if top in b else -1)
            if c["family"] == "birth_death":
                # No context to the right of the sole changed word is included
                # in the description. The wider transplant should be identical.
                assert changed == [q - 1]
                for base in ("full", "complement"):
                    for extra in ("", "_K", "_V", "_KV"):
                        arm = base + extra
                        assert r["scores"][arm] == r["scores"]["desc_" + arm]


def passed(case, reader, arm, code):
    return all(case["rows"][i]["scores"][arm][0] == code for i in READERS[reader])


def eligible(case, reader):
    return passed(case, reader, "A", 0) and passed(case, reader, "B", 1)


def diff(case, reader, arm):
    v = [case["rows"][i]["scores"] for i in READERS[reader]]
    return sum(s[arm][1] - s["A"][1] for s in v) / len(v)


@lru_cache(maxsize=8)
def draws(n):
    return np.random.default_rng(SEED).multinomial(n, np.full(n, 1.0 / n), size=REPS)


def estimates(keep, vectors):
    """Apply the same resampling weights to both arms of every difference."""
    if not keep:
        return [None for _ in vectors]
    labels, index = np.unique([c["cluster"] for c in keep], return_inverse=True)
    weights = draws(len(labels))
    sums = np.stack([np.bincount(index, weights=v) for v in vectors], axis=1)
    boot = (weights @ sums) / (weights @ np.bincount(index))[:, None]
    ci = np.quantile(boot, [0.025, 0.975], axis=0)
    return [dict(mean=float(np.mean(v)), ci95=ci[:, j].tolist())
            for j, v in enumerate(vectors)]


def summarize(cases, reader, arms, matched=False, intervals=True):
    keep = [c for c in cases if eligible(c, reader) and
            (not matched or all(eligible(c, r) for r in READERS))]
    by_cluster = defaultdict(list)
    for j, c in enumerate(keep):
        by_cluster[c["cluster"]].append(j)
    out = dict(
        n=len(cases), clean_A=sum(passed(c, reader, "A", 0) for c in cases),
        clean_B=sum(passed(c, reader, "B", 1) for c in cases),
        eligible=len(keep), clusters=len(by_cluster), ids=[c["id"] for c in keep],
        arms={}, comparisons={},
    )
    if not keep:
        return out
    hits = {a: np.array([int(passed(c, reader, a, 1)) for c in keep]) for a in arms}
    shifts = {a: np.array([diff(c, reader, a) for c in keep]) for a in arms}
    for a in arms:
        n, h = len(keep), int(hits[a].sum())
        same = sum(passed(c, reader, a, 0) for c in keep)
        result = out["arms"][a] = dict(
            hits=h, retained=same, other=n-h-same, shift=float(shifts[a].mean()),
            toward_donor=int((shifts[a] > 0).sum()),
        )
        if keep[0]["family"] == "birth_death" and len(by_cluster) * 2 == n:
            result["people_both"] = sum(bool(hits[a][indices].all())
                                        for indices in by_cluster.values())
        if reader == "fact":
            result["same_as_donor_top"] = sum(
                c["rows"][0]["scores"][a][3] == c["rows"][0]["scores"]["B"][3]
                for c in keep)
    if not intervals:
        return out
    comparisons = [("full", "swap"), ("full", "complement"),
                   ("complement", "names"), ("K", "V"), ("desc_full", "full")]
    for base in BASES:
        for scope in SCOPES:
            k, v, both = [base + "_" + scope + s for s in ("K", "V", "KV")]
            if k in arms:
                comparisons.extend([(base, k), (base, v), (base, both), (v, k)])
    vectors = []
    for left, right in comparisons:
        vectors.extend([hits[left] - hits[right], shifts[left] - shifts[right]])
    stats = iter(estimates(keep, vectors))
    for left, right in comparisons:
        a, b = hits[left], hits[right]
        out["comparisons"][left + " minus " + right] = dict(
            left_only=int((a > b).sum()), right_only=int((b > a).sum()),
            both=int((a * b).sum()), neither=int(((1-a) * (1-b)).sum()),
            delta_hit_rate=next(stats), delta_shift=next(stats),
        )
    return out


def analyze(raw):
    validate(raw)
    arms, cases = raw["arms"], raw["cases"]
    result = dict(
        bootstrap=dict(draws=REPS, seed=SEED, unit="person or category-length cycle"),
        score="top vocabulary token for source and donor, both option orders for pick",
        panels={},
    )
    for family in ("recall", "birth_death"):
        group = [c for c in cases if c["family"] == family]
        if not group:
            continue
        subsets = {"all": group, "single": [c for c in group if c["single"]]}
        if family == "recall":
            del subsets["single"]
            for flag in ("original", "cycle"):
                subsets[flag] = [c for c in group if c[flag]]
        for k in sorted({c["category"] for c in group}):
            subsets[k] = [c for c in group if c["category"] == k]
        panel = result["panels"][family] = {}
        for key, subset in subsets.items():
            panel[key] = {r: summarize(subset, r, arms, intervals=key in ("all", "single", "cycle"))
                          for r in READERS}
        panel["matched"] = {r: summarize(group, r, arms, matched=True) for r in READERS}
        assert panel["matched"]["fact"]["ids"] == panel["matched"]["pick"]["ids"]
    return result


if __name__ == "__main__":
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT
    if path.is_dir():
        path = path / "raw.json"
    print(json.dumps(analyze(json.loads(path.read_text())), indent=2, allow_nan=False))
