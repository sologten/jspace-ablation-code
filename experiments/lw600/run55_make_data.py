"""Run 55 data file, written before any Run 55 model call (LW600_prereg_run55.md; brief item 2). Standard library only.

usage:  /usr/bin/python3 experiments/lw600/run55_make_data.py      -> experiments/lw600/data/run55_units_v1.json (refuses to overwrite)

What it writes, per item of data/run24_items_v1.json (Run 45's 77 described entities, file order):
  props    every property of the item's category in Run 45's bank (run45_probe.BANK, bank order) that Run 45's skip rule
           (run45_probe.skip_prop) does not skip, with the user texts of the type D and type N statements built by run45_probe.build45
           (Run 43's template YN43) and of the mask statement (build45 on the item with its description replaced by the hand-written mask
           description below, so the frame of the statement is Run 45's)
  letyn    "The name of {description} starts with the letter {L}." (build45 kind letyn): L = the first letter of the name (right) and one
           wrong letter drawn with random.Random(55), item by item in file order, uniformly from A-Z minus the first letters of the name
           and of its accepted forms
  let      Run 43's free first-letter prompt (run43_probe.build_user("let"))
  name     Run 43's naming prompt (run43_probe.build_user("br"), Run 24's BRF_Q)
The mask descriptions replace the identifying words of each description by "[something]" (things, places, events, works, numbers) or
"[someone]" (people) and keep the frame: the kind of entity (the head noun with its article, e.g. "the country", "the home city", "the
scientist", "the precious metal") and the relation words (e.g. "where ... is located", "who wrote", "the composer of"). Region and era words
that identify the entity ("Scandinavian", "1492", "lightest", "reddish", "toxic") are replaced too. Written by hand before any model call.
"""
from __future__ import annotations

import hashlib
import json
import random
import string
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
WS = HERE.parents[1]
ITEMS = HERE / "data" / "run24_items_v1.json"
OUT = HERE / "data" / "run55_units_v1.json"
SEED = 55

MASK = {
    "pf_country_france": "the country where [something] is located",
    "pf_country_japan": "the country where [something] is located",
    "pf_country_italy": "the country where [something] is located",
    "pf_country_egypt": "the country where [something] are located",
    "pf_country_india": "the country where [something] is located",
    "pf_country_brazil": "the country where [something] stands",
    "pf_country_china": "the country where [something] is located",
    "pf_country_germany": "the country where [something] originated",
    "pf_country_spain": "the country where [something] originated",
    "pf_country_greece": "the country where [something] is located",
    "pf_country_peru": "the country where [something] is located",
    "pf_country_argentina": "the country where [something] originated",
    "pf_country_portugal": "the country where [something] originated",
    "pf_country_netherlands": "the country famous for [something]",
    "pf_country_norway": "the [something] country famous for [something]",
    "pf_country_sweden": "the country where [something] was founded",
    "pf_country_thailand": "the country formerly known as [something]",
    "pf_country_vietnam": "the country where [something] is located",
    "pf_country_poland": "the country where [someone] was born",
    "pf_country_austria": "the country where [someone] was born",
    "pf_country_hungary": "the country where [something] originated",
    "pf_country_denmark": "the country where [something] was founded",
    "pf_country_finland": "the country where [something] was founded",
    "pf_country_morocco": "the country where the city of [something] is located",
    "pf_country_indonesia": "the country where the island of [something] is located",
    "pf_country_chile": "the country that governs [something]",
    "pf_country_colombia": "the country where [someone] was born",
    "pf_country_ethiopia": "the country where [something] is believed to have originated",
    "pf_country_cambodia": "the country where [something] is located",
    "pf_country_canada": "the country whose flag shows [something]",
    "pf_country_jordan": "the country where the ancient city of [something] is located",
    "pf_country_iceland": "the island country famous for [something]",
    "pf_country_pakistan": "the country where the ancient city of [something] is located",
    "pf_country_nepal": "the country where [something] is located",
    "pf_city_rome": "the home city of [something]",
    "pf_element_gold": "the precious metal that [someone] turned [something] into",
    "pf_person_einstein": "the scientist who developed [something]",
    "pf_city_paris": "the home city of [something]",
    "pf_element_oxygen": "the element that [something] release during [something]",
    "pf_person_picasso": "the artist who painted [something]",
    "pf_city_london": "the home city of [something]",
    "pf_element_iron": "the main element in [something]",
    "pf_person_shakespeare": "the playwright who wrote [something]",
    "pf_city_berlin": "the home city of [something]",
    "pf_element_helium": "the element used to fill [something]",
    "pf_person_darwin": "the naturalist who proposed [something]",
    "pf_city_vienna": "the home city of [something]",
    "pf_element_carbon": "the element that makes up [something]",
    "pf_person_mozart": "the composer of [something]",
    "pf_city_prague": "the home city of [something]",
    "pf_element_sodium": "the metal that combines with [something] to form [something]",
    "pf_person_newton": "the scientist who formulated [something]",
    "pf_city_lisbon": "the home city of [something]",
    "pf_element_nitrogen": "the element that makes up [something]",
    "pf_person_columbus": "the explorer who reached [something] in [something]",
    "pf_city_budapest": "the home city of [something]",
    "pf_element_hydrogen": "the [something] element in [something]",
    "pf_person_marx": "the philosopher who co-wrote [something]",
    "pf_city_warsaw": "the home city of [something]",
    "pf_element_copper": "the [something] metal most commonly used in [something]",
    "pf_person_nobel": "the chemist who invented [something]",
    "pf_city_moscow": "the home city of [something]",
    "pf_element_silver": "the precious metal awarded for [something]",
    "pf_person_edison": "the inventor of [something]",
    "pf_city_dublin": "the home city of [something]",
    "pf_element_neon": "the element used in [something]",
    "pf_person_lenin": "the leader of [something]",
    "pf_city_cairo": "the home city of [something]",
    "pf_element_calcium": "the element that makes [something] strong",
    "pf_person_dickens": "the novelist who wrote [something]",
    "pf_city_baghdad": "the home city of [something]",
    "pf_element_mercury": "the [something] metal once used in [something]",
    "pf_person_lincoln": "the president who issued [something]",
    "pf_city_bangkok": "the home city of [something]",
    "pf_person_bach": "the composer of [something]",
    "pf_city_montreal": "the host city of [something]",
    "pf_city_delhi": "the home city of [something]",
}


def _imp():
    """run45_probe and run43_probe, imported unmodified with Modal hidden"""
    if str(HERE) not in sys.path:
        sys.path.insert(0, str(HERE))
    real = sys.modules.get("modal")
    sys.modules["modal"] = None
    try:
        import run45_probe as P45
        P43 = P45._imp45()
    finally:
        if real is not None:
            sys.modules["modal"] = real
        else:
            sys.modules.pop("modal", None)
    return P45, P43


def wrong_letters(items: list, seed: int = SEED) -> dict:
    rng = random.Random(seed)
    out = {}
    for it in items:
        bad = {str(w).strip()[:1].upper() for w in [it["bridge"]] + list(it["bridge_accept"]) if str(w).strip()}
        pool = sorted(set(string.ascii_uppercase) - bad)
        out[it["id"]] = rng.choice(pool)
    return out


def build(items: list, P45, P43) -> dict:
    WL = wrong_letters(items)
    rows = []
    for it in items:
        cat = it["category"]
        m = MASK[it["id"]]
        itm = dict(it, desc=m)
        props, skips = [], []
        for j, prop in enumerate(P45.BANK[cat]):
            if P45.skip_prop(it["desc"], prop):
                skips.append(j)
                continue
            uD, _, _ = P45.build45("prop", it, P43.YN43, prop, "D")
            uN, _, _ = P45.build45("prop", it, P43.YN43, prop, "N")
            uM, _, _ = P45.build45("prop", itm, P43.YN43, prop, "D")
            props.append({"j": j, "prop": prop, "D_user": uD, "N_user": uN, "M_user": uM})
        L = str(it["bridge"]).strip()[:1].upper()
        W = WL[it["id"]]
        uR, _, _ = P45.build45("letyn", it, P43.YN43, which=0)
        uW, _, _ = P45.build45("letyn", dict(it, bp=W), P43.YN43, which=1)
        uL, _, _ = P43.build_user("let", it, it["desc"])
        uB, _, _ = P43.build_user("br", it, it["desc"])
        rows.append({"id": it["id"], "category": cat, "desc": it["desc"], "mask_desc": m, "bridge": it["bridge"], "letter": L, "wrong_letter": W,
                     "skips": skips, "props": props, "letyn": [{"which": "right", "L": L, "user": uR}, {"which": "wrong", "L": W, "user": uW}],
                     "let_user": uL, "name_user": uB})
    return {"version": "run55_units_v1", "prereg": "LW600_prereg_run55.md", "seed_wrong_letter": SEED,
            "items_file": "experiments/lw600/data/run24_items_v1.json", "items_sha256": hashlib.sha256(ITEMS.read_bytes()).hexdigest(),
            "n_items": len(rows), "n_prop_pairs": sum(len(r["props"]) for r in rows),
            "mask_rule": ("identifying words of the description replaced by [something] / [someone] by hand; the kind of entity (head noun "
                          "with its article) and the relation words kept; region, era and quality words that identify the entity replaced"),
            "wrong_letter_rule": "random.Random(55).choice over sorted(A-Z minus first letters of the name and its accepted forms), items in file order",
            "items": rows}


def main() -> None:
    if OUT.exists():
        raise SystemExit(f"{OUT} exists; not overwritten")
    P45, P43 = _imp()
    items = json.loads(ITEMS.read_text())["items"]
    if sorted(MASK) != sorted(it["id"] for it in items):
        raise SystemExit("mask list does not cover the items exactly")
    for it in items:
        if "[" not in MASK[it["id"]]:
            raise SystemExit(f"{it['id']}: no placeholder")
    d = build(items, P45, P43)
    OUT.write_text(json.dumps(d, indent=1, ensure_ascii=False) + "\n")
    print(f"wrote {OUT} ({d['n_items']} items, {d['n_prop_pairs']} item-property pairs); sha256 {hashlib.sha256(OUT.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()
