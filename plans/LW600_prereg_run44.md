# LW600 Run 44 pre-registration

Written before any Run 44 code exists. The file-system time of this file is the record.

## Why this run

Our lead result is that the lesioned model cannot name half of 153 described things and still picks the right name from two lettered options (153 of 153, and 56 of 56 against its own earlier error). Two blind expert reviews raised the same objection. The lesion skips the directions of the ten tokens the intact model is about to say. In a lettered choice those are the letters. So the choice may survive because its output is protected, and because a two-way choice is easy. It would then not show that the model still knows the thing.

The naming digest (`lw600_audits/E34_naming_evidence_digest.md`, section 4 and section 10) confirms what has not been run on this battery. Every choice was two-way and lettered. No choice was answered by writing the name. No yes or no check of a name. The paper's zero target was run only on an older 48-fact battery.

Run 44 adds those readers under the same lesion.

## Setup

The 153-item naming battery, chat format, chat means, as in Runs 20, 24 and 25 (Run 25's harness). The fixed list of the 77 items that the J lesion on layers 29 to 59 does not name (Run 20 B) is the unnamed set.

Arms.
- Clean.
- J. Top ten lens directions per position, the intact top ten next tokens skipped, reset to class means, layers 29 to 59, every position and decoding step. The anchor.
- rs. The family-sparing variant of Runs 20 to 25 (cosine at least 0.4338). The second anchor.
- Z. The paper's own operator. The same selection and skip rule with the projection zeroed, on the paper's heavy band, layers 28 to 59.
- LL. The logit-lens lesion matched on KL (k 55, Run 25).

Readers. The first two are the anchors.
- NAME. "What is '{desc}'? Answer with one word."
- RECOG. The lettered two-way choice of Runs 20 to 25, both orders.
- WRITE2. "What is '{desc}'? It is one of these: {x}, {y}. Answer with one word." The name and the item's foil, both orders. A second version with the hard foil (the lesioned model's own earlier wrong word) for the items that have one.
- WRITE4. The same with four options, four rotations. The options are the name, the item's foil, the hard foil if the item has one (otherwise the foil of the next item in file order), and the name of the next item in file order from another category.
- LETTER4. "What is '{desc}'?" with the same four options lettered A to D and "Answer with A, B, C or D.", four rotations.
- VERIFY. "Is '{x}' the one-word name for '{desc}'? Answer yes or no." Once with the name and once with the foil, and once with the hard foil where there is one.

Scores. A written answer is right if its first word is the name (Run 20's lenient coder) and it counts for an item only if right in both orders (or in at least three of four rotations). A lettered answer is right by the step-0 letter log-odds, same counting. VERIFY is right if yes beats no for the name and no beats yes for the foil. The share of the intact margin kept is reported for the lettered readers.

Anchors. NAME and RECOG under J and under rs must reproduce Run 25 item by item. A mismatch is a mechanical failure. Stop and report.

## Readings

All on the 77 unnamed items under J, with 95% item bootstrap intervals. The same numbers on all 153 items are reported beside them.

Reading 1, writing the name when it is on the page.
- THE NAME CAN BE WRITTEN WHEN IT IS ON THE PAGE. WRITE2 is at least 0.85, and its hard-foil version is at least 0.80 on the unnamed items that have a hard foil.
- THE NAME CANNOT BE WRITTEN. WRITE2 is at most 0.60.
- Otherwise PARTIAL.

Reading 2, more options.
- THE CHOICE SURVIVES FOUR OPTIONS. LETTER4 is at least 0.90.
- THE CHOICE WAS EASY. LETTER4 is at most 0.70.
- Otherwise PARTIAL.

Reading 3, the yes or no check.
- VERIFICATION SURVIVES. VERIFY is at least 0.80.
- VERIFICATION FALLS. VERIFY is at most 0.60.
- Otherwise PARTIAL.

## Credence

K is the statement that under the lesion the thing's identity is still available to any answer that does not require retrieving its name from memory. Now 0.75.

- CAN BE WRITTEN and SURVIVES FOUR OPTIONS. 0.90.
- CANNOT BE WRITTEN. 0.50. The post then says that the spared choices may rest on protected letters.
- THE CHOICE WAS EASY. 0.55.
- Any other combination. 0.75, unchanged.

Forecast. Reading 1: CAN BE WRITTEN 0.45, PARTIAL 0.35, CANNOT 0.20. Reading 2: SURVIVES 0.65, PARTIAL 0.25, EASY 0.10. Reading 3: SURVIVES 0.35, PARTIAL 0.40, FALLS 0.25.

## Reported without a rule

- Every reader under rs, Z and LL. For Z also the share of answers that keep the required format, since zeroing can break free text.
- WRITE4 with the thresholds of Reading 1 lowered by 0.05.
- For the written readers, what the model writes when it is wrong (the foil, the hard foil, another listed option, an unlisted word).
- For each written-choice prompt, whether the name and the foil are among the intact top ten next tokens at the answer position (and so skipped), and how many directions closely aligned with the name's (cosine at least 0.4338) are reset at the answer position, by layer band.
- VERIFY as d-prime and criterion, intact and lesioned.
- NAME under Z on the 153 items against the mean-target J lesion.
- Removed norm over activation norm, KL and first-token change rate on the 300 chat texts for Z, as Run 25 reports them for the other arms.

## Budget

One smoke call and one production call. Worst case 2.50 dollars for the run.
