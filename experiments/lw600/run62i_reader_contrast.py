"""Within-item analysis of 62i, independent of all story experiments.

Post-hoc contrast of K vs V restoration by answer format and time window.
Analyze the same clean pairs in both readers. Preserve reuse of descriptions
by resampling entire category/length strata and all their conditions together.
"""

from collections import Counter
from pathlib import Path
import json
import hashlib

import numpy as np

from run62i_fact import get_data
from run62i_fact_analysis import validate, eligible, estimates, REPS, SEED

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1] / "results/lw600/run62i"
ORDERS = {"free": [0], "pick": [1, 2], "pick0": [1], "pick1": [2]}


def whole(c, side, token):
    words = [c["answers"][side], *c["accept"][side]]
    return token.strip().casefold() in {x.strip().casefold() for x in words}


def analyze_sample(cases, strict=False):
    arrays = {}

    def vector(reader, arm, margin=False):
        key = reader, arm, margin
        if key in arrays:
            return arrays[key]

        def score(c):
            group = [c["rows"][j]["scores"] for j in ORDERS[reader]]
            if margin:
                return np.mean([s[arm][1] - s["A"][1] for s in group])
            return int(
                all(
                    s[arm][0] == 1
                    and (not strict or reader != "free" or whole(c, 1, s[arm][2]))
                    for s in group
                )
            )

        a = np.array([score(c) for c in cases])
        arrays[key] = a
        return a

    def hit(r, a):
        return vector(r, a)

    out = dict(
        n=len(cases),
        clusters=len(set(c["cluster"] for c in cases)),
        distinct_recipients=len(set(c["indices"][0] for c in cases)),
        categories=dict(Counter(c["category"] for c in cases)),
        ids=[c["id"] for c in cases],
    )
    arms = cases[0]["rows"][0]["scores"]
    out["transfers"] = {r: {a: int(hit(r, a).sum()) for a in arms} for r in ORDERS}
    out["paired"] = {}
    values = {}
    for base in ("full", "complement", "desc_full", "desc_complement"):
        for r in ("free", "pick"):
            for window in ("", "all_", "prior_"):
                if base + "_" + window + "K" not in arms:
                    continue
                for part in ("K", "V", "KV"):
                    a = base + "_" + window + part
                    n = hit(r, base)
                    ret = hit(r, a)
                    out["paired"][f"{r}/{a}"] = dict(
                        before=int(n.sum()),
                        retained=int((ret * n).sum()),
                        added=int((ret * (1 - n)).sum()),
                    )
    for base in ("full", "complement"):
        for margin, label in [(False, "hits"), (True, "log_odds")]:

            def difference(r, window):
                prefix = base + "_" + window
                # Positive means restoring values was less disruptive.
                return vector(r, prefix + "V", margin) - vector(r, prefix + "K", margin)

            for w in ("", "all_", "prior_"):
                f, p = difference("free", w), difference("pick", w)
                key = base + "/" + label + "/" + (w.strip("_") or "pair")
                for suffix, v in [("free", f), ("pick", p), ("pick_minus_free", p - f)]:
                    values[key + "/" + suffix] = v
            for r in ("free", "pick"):
                values[base + "/" + label + "/all_minus_pair/" + r] = difference(
                    r, "all_"
                ) - difference(r, "")
    for arm in ("swap", "swap_site", "push2", "full", "complement"):
        values[arm + "/free_minus_pick"] = hit("free", arm) - hit("pick", arm)
    values["swap_gap_minus_full_gap"] = (
        values["swap/free_minus_pick"] - values["full/free_minus_pick"]
    )
    out["estimates"] = dict(zip(values, estimates(cases, list(values.values()))))
    out["common_full_wins"] = {}
    common = hit("free", "full") * hit("pick", "full")
    for r in ("free", "pick"):
        out["common_full_wins"][r] = {
            arm: int((common * hit(r, arm)).sum()) for arm in arms
        }
    return out


def main():
    raw = json.loads((BASE / "raw.json").read_text())
    validate(raw)
    for name, digest in raw["file_sha256"].items():
        assert hashlib.sha256((HERE / name).read_bytes()).hexdigest() == digest
    assert (
        hashlib.sha256(json.dumps(get_data(), sort_keys=True).encode()).hexdigest()
        == raw["data_sha256"]
    )
    keep = [
        c
        for c in raw["cases"]
        if c["family"] == "recall" and all(eligible(c, r) for r in ("fact", "pick"))
    ]
    for c in keep:
        assert len({tuple(r["ids"][0][: r["desc_span"][1]]) for r in c["rows"]}) == 1
        assert len({tuple(r["ids"][1][: r["desc_span"][1]]) for r in c["rows"]}) == 1
    strict = [
        c
        for c in keep
        if all(
            whole(c, i, c["rows"][0]["scores"][a][2]) for i, a in enumerate(("A", "B"))
        )
    ]
    summary = dict(
        seed=SEED,
        draws=REPS,
        unit="category and length stratum",
        effect="restored V minus restored K",
        matched=analyze_sample(keep),
        complete_token=analyze_sample(strict, True),
    )
    for key in ("original", "cycle"):
        summary[key] = analyze_sample([c for c in keep if c[key]])
    for cat in sorted({c["category"] for c in keep}):
        summary["category_" + cat] = analyze_sample(
            [c for c in keep if c["category"] == cat]
        )
    (BASE / "reader_contrast.json").write_text(
        json.dumps(summary, allow_nan=False, indent=2) + "\n"
    )
    for name, s in summary.items():
        if not isinstance(s, dict):
            continue
        print(name, s["n"], s["clusters"], s["distinct_recipients"])
        for r, counts in s["transfers"].items():
            print(
                r,
                *[
                    counts[k]
                    for k in (
                        "swap",
                        "full",
                        "full_K",
                        "full_V",
                        "full_all_K",
                        "full_all_V",
                        "complement",
                        "complement_all_K",
                        "complement_all_V",
                    )
                ],
            )


if __name__ == "__main__":
    main()
