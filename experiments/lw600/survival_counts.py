"""Counts behind "Does the ablation reach the step before the answer?" in Appendix C (the run in results/lw600/dd26survival).

    python3 experiments/lw600/survival_counts.py            prints the counts from results/lw600/survival_per_prompt.json
    python3 experiments/lw600/survival_counts.py --build    writes that file from the run's raw archives, which are not in the public copy

"Word" below is the word for the step before the answer, such as "bathroom" in: stamp, cabinet, bathroom, pink house.
"""
import json, math, sys, zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW, OUT = ROOT / "results/lw600/dd26survival", ROOT / "results/lw600/survival_per_prompt.json"
LAYERS, SPOTS = range(29, 60), ("thing asked about", "question mark", "last token of the prompt")
ARMS = {"mean_bridge": "all 43 words", "mean_two": "the story's two words", "mean_placebo": "149 unrelated J-vectors"}


def build():
    z = lambda shard, kind, name: json.loads(zipfile.ZipFile(RAW / f"sv26{shard}.{kind}.zip").read(name))
    items = {t["uid"]: t for t in json.loads((RAW / "items.json").read_text())}
    rows, left = [], {}
    for s in "ab":
        info, audit = z(s, "observed", "rows.json")["rows"], z(s, "observed", "audit.json")
        assert [r["uid"] for r in info] == audit["uid"]
        intact, ablated = ({r["uid"]: r for r in z(s, "observed", f)} for f in ("clean.json", "J.json"))
        arms = {a: {r["uid"]: r for r in rs} for a, rs in z(s, "causal", "causal.results.json").items()}
        for d in z(s, "causal", "causal-diagnostics.json").values():
            for a in ARMS:
                if a in d and a != "mean_placebo":
                    left.setdefault(a, [0.0, 0.0]); left[a][0] += d[a]["contrast_left"]; left[a][1] += d[a]["contrast_want"]
        for i, r in enumerate(info):
            t, m, u = items[r["page"]], r["mid"], r["uid"]
            sign, at = (1 if m == 0 else -1), audit["data"]
            hits = {spot: [l for l in LAYERS if at[str(l)]["sel_brforms"][i][p][m]] for p, spot in enumerate(SPOTS)}
            row = {"id": u, "story": r["page"], "type": t["schema"], "for_choosing": bool(r["pilot"]), "word": t["bridge"][m], "other_word": t["bridge"][1 - m], "answer": t["ends"][r["y"]],
                   "layers_where_the_word_is_reset": hits,
                   "lead_of_the_word_at_question_mark_after_59": {k: round(sign * at["59"][f + "_br"][i][1], 4) for k, f in (("intact", "clean"), ("ablated", "post"))},
                   "intact": [intact[u]["word"], intact[u]["ok"]], "ablated": [ablated[u]["word"], ablated[u]["ok"]]}
            if u in arms["mean_bridge"]: row["ablated_and_also_reset"] = {ARMS[a]: [arms[a][u]["word"], arms[a][u]["ok"]] for a in ARMS}
            rows.append(row)
    share = {ARMS[a]: round(1 - math.sqrt(x / y), 4) for a, (x, y) in left.items()}
    OUT.write_text(json.dumps({"about": "One entry per prompt. [first token, 1 if right]. Layers are zero-based block outputs.", "share_of_the_difference_between_the_two_words_removed": share, "prompts": rows}, indent=0))
    print("wrote", OUT.relative_to(ROOT), len(rows), "prompts")


def count():
    d = json.loads(OUT.read_text()); rows = [r for r in d["prompts"] if not r["for_choosing"]]
    layers = lambda r: {l for v in r["layers_where_the_word_is_reset"].values() for l in v}
    lead = lambda k: sum(r["lead_of_the_word_at_question_mark_after_59"][k] > 0 for r in rows)
    print(f"stories: {len({r['story'] for r in d['prompts']})}, of which {len({r['story'] for r in rows})} for the counts ({len(rows)} prompts, four versions each)")
    print("types among them:", {t: len({r["story"] for r in rows if r["type"] == t}) for t in sorted({r["type"] for r in rows})})
    print("word among the ten reset J-vectors (any spelling, three tokens): before layer 55 in", sum(min(layers(r), default=99) < 55 for r in rows), "prompts, at layer 59 in", sum(59 in layers(r) for r in rows))
    print("right word scores above the other word, question mark after layer 59:", lead("ablated"), "ablated,", lead("intact"), "intact, of", len(rows))
    q = [r for r in rows if "ablated_and_also_reset" in r]
    print(f"questions with the extra reset: {len(q)}. Right: intact {sum(r['intact'][1] for r in q)}, ablated {sum(r['ablated'][1] for r in q)}, "
          + ", ".join(f"also reset {a} {sum(r['ablated_and_also_reset'][a][1] for r in q)}" for a in ARMS.values()))
    print("share of the difference between the two words removed:", d["share_of_the_difference_between_the_two_words_removed"])


build() if "--build" in sys.argv[1:] else count()
