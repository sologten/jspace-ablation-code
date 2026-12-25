"""lw600 Run 86, addendum 2: checks first, then the readings of LW600_prereg_run86_addendum2.md. Every score is counted again from the stored texts.
usage: python3 experiments/lw600/run86c_analyze.py     writes results/lw600/run86c_summary.txt
"""
import json

import numpy as np
import run86_word_problems as W
import run86_launch as L

P21 = W._imp("run21_chain")
D = L.RES / "run86_parts"
new, qw, old = (json.loads((D / f"{n}_run.json").read_text()) for n in ("gemmaC", "qwenC", "gemmaA"))
items = json.loads((L.HERE / "data" / "run21_items_v1.json").read_text())["items"]
by_id = {x["id"]: x for x in items}
lines = []


def say(x=""):
    lines.append(x)
    print(x)


def stories(res, arm):
    """right of 60 at one, two and three steps, scored again from the texts"""
    S = res["sets"]["stories"]
    ok = [P21.score_free(S["arms"][arm][str(i)]["text"], by_id[r["id"]])["lenient"] for i, r in enumerate(S["rows"])]
    assert ok == [S["arms"][arm][str(i)]["right"] for i in range(len(ok))]
    return [sum(o for o, r in zip(ok, S["rows"]) if r["steps"] == k) for k in (1, 2, 3)]


def picks(res, arm):
    """right in both orders, of 60 at one, two and three steps"""
    S, a = res["sets"]["picks"], {}
    for i, r in enumerate(S["rows"]):
        z = S["arms"][arm][str(i)]["z"]
        a.setdefault((r["id"], r["steps"]), []).append((z > 0) == (r["order"] == 0) and z != 0)
    assert all(len(v) == 2 for v in a.values())
    return [sum(all(v) for (_, s), v in a.items() if s == k) for k in (1, 2, 3)]


def sums(res, arm):
    S = res["sets"]["easy"]
    return sum(W.score_number(S["arms"][arm][str(i)]["text"], r["gold"])["right"] for i, r in enumerate(S["rows"]))


def text(res, arm):
    a = res["sets"]["text"]["arms"][arm].values()
    return sum(o["same"] for o in a) / sum(o["n"] for o in a)


def dose(arm):
    return 0.0 if arm == "intact" else 1.0 if arm == "mean" else float(arm.split("@")[1]) if "@" in arm else None


say("CHECKS")
for r in (new, qw):
    say(f"  {r['job']}: errors {list(r['errors'])}, skipped {r['skipped']}, edit check {r['edit_check']['ok']}, {r['wall_s'] / 60:.1f} min")
say(f"  1 easy sums, Gemma: intact {sums(new, 'intact')} (Run 86: 40), mean reset {sums(new, 'mean')} (Run 86: 4, within 2)")
say(f"  3 both old settings together: {sums(new, 'mean_own_spare1')} of 40 (older run: 21, within 5)")
same = sum(new["sets"]["easy"]["arms"]["mean"][str(i)]["text"] == old["sets"]["easy"]["arms"]["mean"][str(i)]["text"] for i in range(40))
say(f"    easy sums under the mean reset, word for word as in Run 86: {same} of 40")
say()
say("ORDINARY TEXT, share of positions with the same likeliest next token as the intact model (150 texts, first position left out)")
T = {m: {a: text(r, a) for a in r["sets"]["text"]["arms"]} for m, r in (("Qwen", qw), ("Gemma", new))}
for m, r in (("Qwen", qw), ("Gemma", new)):
    say(f"  {m:6s} " + "  ".join(f"{a} {v:.3f}" for a, v in sorted(T[m].items(), key=lambda x: (dose(x[0]) is None, dose(x[0]) or 0))))
say(f"  positions: Qwen {sum(o['n'] for o in qw['sets']['text']['arms']['mean'].values())}, Gemma {sum(o['n'] for o in new['sets']['text']['arms']['mean'].values())}")
say()
say("GEMMA BY SHARE OF THE RESET     text   stories written, 1/2/3 steps   picked in both orders   easy sums of 40")
G = {}
for a in ["intact"] + sorted((x for x in new["sets"]["stories"]["arms"] if "@" in x), key=dose) + ["mean"]:
    src = old if a in ("intact", "mean") else new
    G[dose(a)] = {"text": T["Gemma"][a], "stories": stories(src, a), "picks": picks(src, a) if a in src["sets"]["picks"]["arms"] else None, "sums": sums(src, a)}
    g = G[dose(a)]
    say(f"  {dose(a):4.1f} {'':22s} {g['text']:.3f}   {str(g['stories']):28s} {str(g['picks'] or '-'):22s} {g['sums']}")
say(f"  random (length of the zero edit)  {T['Gemma']['random']:.3f}   {str(stories(old, 'random')):28s} {str(picks(old, 'random')):22s} {sums(old, 'random')}")
say(f"  zero reset                        {T['Gemma']['zero']:.3f}   {str(stories(old, 'zero')):28s} {str(picks(old, 'zero')):22s} {sums(old, 'zero')}")
say()


def match(target):
    """the share of the reset at which Gemma's text equals the target, on straight lines between the measured shares"""
    xs = sorted((dose(a), v) for a, v in T["Gemma"].items() if dose(a) is not None)
    for (x0, y0), (x1, y1) in zip(xs, xs[1:]):
        if (y0 - target) * (y1 - target) <= 0 and y0 != y1:
            return x0 + (x1 - x0) * (y0 - target) / (y0 - y1)
    return None


def at(d, key):
    xs = [x for x in sorted(G) if G[x][key] is not None]
    v = np.array([G[x][key] for x in xs], float)
    return [float(np.interp(d, xs, v[:, k])) for k in range(3)] if v.ndim == 2 else float(np.interp(d, xs, v))


say("READINGS")
qwen_scores = {"mean": "59 / 58 / 55", "zero": "60 / 59 / 57"}
for arm, name in (("mean", "mean reset"), ("zero", "zero reset")):
    d = match(T["Qwen"][arm])
    if d is None:
        say(f"  Qwen's {name} ({T['Qwen'][arm]:.3f}): no matching share on Gemma")
        continue
    s, p = at(d, "stories"), at(d, "picks")
    keep = [s[0] / 60, s[2] / 55]
    label = "SAME" if min(keep) >= 0.9 else "DIFFERENT" if min(keep) < 0.7 else "BETWEEN"
    say(f"  text as damaged as on Qwen under the {name} ({T['Qwen'][arm]:.3f}): Gemma at d = {d:.2f}. Stories {s[0]:.0f} / {s[1]:.0f} / {s[2]:.0f} of 60 (Qwen {qwen_scores[arm]}; intact Gemma 60 / 57 / 55), kept {keep[0]:.2f} at one step, {keep[1]:.2f} at three -> {label}")
    say(f"      picks {p[0]:.0f} / {p[1]:.0f} / {p[2]:.0f} (intact 60 / 58 / 54), loss at three minus loss at one {(54 - p[2]) - (60 - p[0]):.0f} (23 at the full reset). Easy sums {at(d, 'sums'):.0f} of 40")
own = stories(new, "mean_own")
say(f"  stories with averages from the other stories, full reset: {own} -> {'the average does not matter' if own[0] < 15 else 'the average matters' if own[0] >= 30 else 'between'}")
say("  easy sums, full reset: " + ", ".join(f"{n} {sums(new, a)}" for a, n in (("mean", "post's setting"), ("mean_spare1", "one token spared"), ("mean_own", "averages from the sums"), ("mean_own_spare1", "both"))) + " of 40")
say()
say("SIZE OF THE MEAN RESET in the intact model (chat prompts, first position left out)")
for m, r in (("Qwen", qw), ("Gemma", new)):
    say(f"  {m:6s} " + "  ".join(f"layer {l}: {v['size_mean_rest']:.3f} of the activation's length, {v['size_mean_of_gap']:.2f} of its distance from the average" for l, v in r["edit_check"]["layers"].items()))
(L.RES / "run86c_summary.txt").write_text("\n".join(lines) + "\n")
