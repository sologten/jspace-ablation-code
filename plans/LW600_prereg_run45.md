# LW600 Run 45 pre-registration

Written before any Run 45 code exists. The file-system time of this file is the record. This file is not edited after the run.

## Why this run

The paper tests broadcast with its swap. In its section 3.4 an argument is named in the prompt ("the capital of France is"), the lens vectors of France and another country are swapped at every position across a band of layers, and several functions of the argument are read out. It reports 76 of 192 trials at natural size and 101 of 192 at double strength. Every consumer in that test produces a word.

Run 43 repeated this on Qwen3.6-27B with the paper's clamped exchange. Free answers followed the swap (0.91, 0.73, 0.66 for three questions on described entities, 0.94, 0.65, 0.47 on named ones), and so did naming the entity (0.87) and the first letter of its name (0.99). A lettered choice of the answer (0.05, 0.09) and a yes or no on the answer (0.16, 0.03) mostly did not. Two things are confounded in that contrast. The lettered choice and the yes or no both put a candidate answer on the page, which brings its own lens label and may let the model match the candidate against the description without settling the entity. And we have never shown that a yes or no reader can follow the swap at all.

Run 45 separates these. It asks yes or no questions about the entity that name no candidate answer, yes or no questions about the entity's name, and yes or no questions about which entity it is. It also swaps at the entity's own tokens only, to see how far the swapped content travels along the sequence, and it repeats the main readers at double and quadruple strength, as the paper does at double strength.

Checked before writing (lw600_audits/E36_swap_inventory.md, E38, and the Run 43 summary): no yes or no reader without a candidate, no yes or no on the first letter or on the entity's identity, and no clamped exchange at more than natural size has been run. A description-only exchange was run once (Run 35, free answer 0.32) in a run that failed its own guard.

## Setup

Model, lens, items and code base: Run 43's (Qwen3.6-27B, released lens, the 77 Part F items in `experiments/lw600/data/run24_items_v1.json`, chat format). The operator is Run 43's exchange IX, which is Run 30's px_fn: the activation's coordinates on the two raw lens rows of B and B' are held at the swapped clean values at every layer of the band and every decoding step.

Strength. For a strength a, the held target is c_clean + a (swap(c_clean) - c_clean). a = 1 is Run 43's operator and must reproduce it exactly.

Position sets.
- N (Run 43's): from the first token of the entity's slot to the end of the sequence. No prompt in this run lists candidates in the lettered sense, so nothing is excluded except in the anchor reader that has them.
- S (slot only): the tokens of the entity's slot (the description or the name) and nothing else.

Bands. WS 24 to 59, EARLY 24 to 39, LATE 40 to 59.

Arms. IX|WS, IX|EARLY, IX|LATE (a = 1, set N). IX2|WS and IX4|WS (a = 2 and 4, set N). IXS|WS (a = 1, set S).

### Readers

All yes or no readers use Run 43's template `Is this true? {s}\nAnswer yes or no.` and Run 43's yes or no scoring. z is the log-odds of yes against no at the first answer token. A prompt is valid if the yes plus no mass is above 0.5.

1. **PROP, a property of the thing, no candidate answer on the page.** s is `{Subject} {is/was} {property}.` The subject is the description with a capital first letter (type D) or the name (type N). The property comes from the fixed bank below. People take "was", the rest "is".
2. **LETYN, the first letter of the name.** s is `The name of {description} starts with the letter {L}.` with L the first letter of B (statement 0) and of B' (statement 1). Type D only. Items whose two names share a first letter are left out.
3. **IDYN, which entity it is.** s is `{Description, capital first letter} {is/was} {name}.` with the name B (statement 0) and B' (statement 1). Type D only.
4. Anchors, unchanged from Run 43: free answer to question 1 (types D and N), naming the entity, the free first letter, and the yes or no on the question 1 answer (type D).

### Property bank (fixed here, in this order)

Countries: an island country | a landlocked country | a monarchy | home to more than one hundred million people | a country where people drive on the left side of the road | crossed by the equator | larger than one million square kilometres in area | a country with a tropical climate.

Cities: a national capital | a city with more than five million inhabitants | a city with a hot desert climate | a city in the tropics | a city on an island | a city where snow is common in winter | a port city on the sea coast | a city founded more than two thousand years ago.

People: a scientist | an artist or a musician | a writer | a political leader | born before the year 1800 | alive during the twentieth century | an inventor | a composer.

Elements: a metal | a noble gas | an element with an atomic number above twenty | a liquid at room temperature | an element that conducts electricity well | one of the main gases in the air | a precious metal used in jewellery | a gas at room temperature.

No property names a place, a person or an element. The last element property repeats a word of that category's third question (state at room temperature) and is last in order for that reason.

A property is skipped for an item when the item's description and the property share a word of five or more letters (ignoring "country", "city", "element", "where" and "which"), so that the page never states the property. Example: "a metal" is skipped for a description that says "the precious metal that ...".

### Units, chosen inside the run from clean passes only

For every item and every property of its category the clean model answers three prompts: type D about B, type N about B, type N about B'. A property is DIFF for the item if all three are valid with |z| at least 1.0, D about B and N about B have the same sign, and N about B' has the opposite sign. It is AGREE if all three are valid with |z| at least 1.0 and have the same sign.

Per item the run keeps at most one DIFF property whose answer for B is yes (direction yes to no), at most one whose answer for B is no (direction no to yes), at most one AGREE property answered yes and at most one answered no. In each case it is the first in bank order. Each kept property gives one type D unit and one type N unit.

LETYN and IDYN units are kept if the clean model answers statement 0 yes and statement 1 no, both valid.

### Scoring

- PROP DIFF unit: FLIP if the edited prompt is valid and its z has the sign of the clean answer about B'. Closure is (z_clean(B) - z_edit) / (z_clean(B) - z_clean(B' named)).
- PROP AGREE unit: CHANGED if the edited z has the opposite sign to the clean one or the prompt is no longer valid.
- LETYN and IDYN: FLIP if both statements reverse (statement 0 to no and statement 1 to yes). Also reported: statement 0 turned to no alone, statement 1 turned to yes alone.
- Anchors: Run 43's codes.

Rates are means over units. Intervals are 95% from a bootstrap over items.

For PROP, F_yn and F_ny are the flip rates of the two directions and F is their plain average. G_yes and G_no are the CHANGED rates of the AGREE units the clean model answers yes and no. They measure how often the edit turns a yes into a no, or a no into a yes, when the two entities do not differ. G is their plain average.

## Mechanical checks

- a = 1 on set N reproduces Run 43's stored edit on Run 43's anchor rows: free answer to question 1 (D and N), naming, first letter and the yes or no on the answer, under IX|WS. At least 95% of rows with the same code, and each reader's flip rate within 0.03 of Run 43's. Small differences from batch composition are expected with 16-bit floats. A larger difference is a mechanical failure: stop and report.
- Clamp error at edited positions below 1e-4 for every arm and strength.
- In IXS no position outside the slot is edited (count logged per row).

## Readings

All on IX|WS unless stated.

**Guard.** At least 40 items give a DIFF unit, with at least 25 units in each direction, and the free answer to question 1 on described entities flips at least 0.60 on the items that give DIFF units. Otherwise PROP is UNREADABLE.

**Reading 1, judgements about the thing (PROP), stated for type D and for type N separately.**
- JUDGEMENTS FOLLOW: F at least 0.50 and both F_yn and F_ny at least 0.35.
- A SHIFT TOWARD ONE ANSWER, NOT A SWAP: one direction at least 0.35 and the other at most 0.15.
- JUDGEMENTS DO NOT FOLLOW: F at most 0.20 and neither direction above 0.35.
- Otherwise PARTIAL.
Reported beside it: G_yes, G_no, closure, F_yn minus G_yes and F_ny minus G_no. If a direction's flip rate is no higher than the matching G, its flips are not specific to the swapped entity, and the summary says so in words.

**Reading 2, can a yes or no reader follow at all (LETYN).**
- A YES OR NO CAN FOLLOW: flip rate at least 0.50.
- IT DOES NOT: at most 0.20.
- Otherwise PARTIAL.

**Reading 3, which entity (IDYN).** Same thresholds and labels as Reading 2, with the words "THE IDENTITY JUDGEMENT FOLLOWS" and "DOES NOT FOLLOW".

**Reading 4, along the sequence (IXS|WS).** With the exchange at the entity's own tokens only:
- THE SWAP TRAVELS: the free answer to question 1 on described entities flips at least 0.50.
- IT MOSTLY STAYS PUT: at most 0.25.
- Otherwise PARTIAL.
Reported beside it: the same for named entities, naming, the first letter, PROP, and at the final position (not edited in this arm) the share of units where the alternative's lens coordinate exceeds the original's at layers 28, 32, ..., 56, 59, against the clean share.

**What each pattern would mean (fixed now).**
- PROP does not follow and LETYN follows: at natural size the swap reaches judgements about the word and not judgements about the thing.
- PROP does not follow and LETYN does not follow: yes or no judgements do not follow at natural size whatever they are about. The contrast with free answers stands, but it is a contrast of response type and cannot be put down to word against thing.
- PROP follows on described entities: judgements follow once no candidate is on the page. The earlier failures of the lettered choice and the yes or no on the answer are then best explained by the candidate on the page, and this counts for the paper's broadcast reading.

**Credence.** S = "at natural size the paper's swap changes what the model says about an entity and not what it judges true of the thing". Before: 0.60.
- JUDGEMENTS DO NOT FOLLOW on both types: 0.85.
- JUDGEMENTS FOLLOW on type D: 0.25. On both types: 0.15.
- A SHIFT label on type D: 0.65.
- UNREADABLE: unchanged.
- Anything else: 0.55.

## Reported without a rule

- Every reader under IX|EARLY and IX|LATE.
- Strength series a = 1, 2, 4 on WS for PROP (both types), LETYN, IDYN, the yes or no on the answer and the free answer. The paper's double strength is a = 2.
- PROP by category and by property, and the number of units each property gives.
- Edit norm over activation norm by arm, strength and layer.
- The clean table of all item by property answers (for the record of how units were chosen).

## Cost

One smoke call (2 items per category) and one production call. Worst case for the whole run $3.00, with the arithmetic written into `experiments/lw600/run45_calls.txt` before the production spawn. On a mechanical failure the builder stops and reports. Only the orchestrator authorises a rerun, under new file names.
