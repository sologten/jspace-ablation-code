# LW600 Run 47 pre-registration

Written before any Run 47 code exists. The file-system time of this file is the record. This file is not edited after the run.

## Why this run

Runs 43 and 45 found, on Qwen3.6-27B, that the paper's swap at natural size changes what the model writes about an entity (free answer 0.91, its name 0.87, the first letter 0.99) far more than what it judges or picks (a yes or no about a property with no candidate on the page 0.19, a yes or no on the answer 0.16, a lettered choice 0.05). That is one model and one lens. The paper's authors released a lens for Gemma-3-27B, and this repository already loads it. Run 47 asks whether the same split appears there.

Checked before writing (lw600_audits/E39_second_model_inventory.md): no swap of any kind has been run on a second model. A naming battery under the lesion has (Run 5).

## Setup

Model: Gemma-3-27B-it with the released Jacobian lens (the `gemma27` entry of the project's model table). Chat format with Gemma's own template.

Operator: Run 45's clamped exchange of the two raw lens rows of B and B' (Run 30's px_fn), with Gemma's lens rows. Position set N: from the first token of the entity's slot to the end, with stated or listed candidates left unedited where a reader has them.

Layers. The paper's workspace band scaled to Gemma's 62 layers. WS 24 to 57, the band the project already uses for this model. EARLY 24 to 38. LATE 39 to 57. If the lens does not cover part of a band, the band is cut to the covered layers and the summary says so.

Arms: IX|WS, IX|EARLY, IX|LATE at natural size, and IX2|WS at double strength (Run 45's strength rule).

Items: the 77 items of `experiments/lw600/data/run24_items_v1.json`. An item is usable if B and B' each have a single-token form in Gemma's tokenizer in the form the lens table uses. Unusable items are skipped and listed, not a reason to abort.

Readers, each as in Runs 43 and 45, gated on Gemma's own clean answers by Run 43's gate (the clean model answers correctly for B, and answers the alternative-named prompt with B''s answer):
- Free answer to question 1, entity described (D) and named (N).
- Naming the entity (D). The free first letter of its name (D).
- Yes or no on the question 1 answer (D), stated answer unedited.
- Lettered choice of the question 1 answer (D), both orders, candidates unedited.
- PROP: yes or no on a property of the thing with no candidate on the page, types D and N. Run 45's property bank, word-overlap skip rule and unit rule, with the units chosen inside this run from Gemma's clean passes.

Scoring and statistics as in Run 45 (flip rates over units, 95% bootstrap over items, F the plain average of the two directions, G_yes and G_no on units where the two entities agree).

## Mechanical checks

- Clamp error below 1e-4 at edited positions. Edited-position counts logged per row.
- At least 40 usable items. Fewer is UNREADABLE.

## Readings (IX|WS)

**Guard.** The free answer on described entities is kept for at least 30 items and flips at least 0.50. Otherwise UNREADABLE: the swap does not work on this model with this lens well enough to ask what follows it. That would itself be reported, since the paper's effect would then not replicate here.

**Reading 1, what is said.** The flip rates of the free answer (D and N), naming and the first letter, with intervals. No label beyond the guard.

**Reading 2, judgements about the thing (PROP), types D and N.** Run 45's labels and thresholds: JUDGEMENTS FOLLOW (F at least 0.50 and both directions at least 0.35), A SHIFT TOWARD ONE ANSWER (one direction at least 0.35, the other at most 0.15), JUDGEMENTS DO NOT FOLLOW (F at most 0.20 and neither direction above 0.35), otherwise PARTIAL. PROP needs at least 25 items giving a unit where the entities differ, with at least 15 units in each direction, or it is UNREADABLE.

**Reading 3, the split.**
- THE SPLIT REPLICATES: the described free answer flips at least 0.60, and PROP on type D, the yes or no on the answer and the lettered choice each flip at most 0.25.
- THE SPLIT DOES NOT REPLICATE: PROP on type D or the yes or no on the answer flips at least 0.50.
- Otherwise PARTIAL.

**Credence.** T = "the split between what the swap makes the model say and what it makes it judge holds in a second model family". Before: 0.55. REPLICATES: 0.85. DOES NOT REPLICATE: 0.15. PARTIAL: 0.50. UNREADABLE: unchanged.

## Reported without a rule

Every reader under IX|EARLY, IX|LATE and IX2|WS. PROP by category. The list of usable items and kept counts per reader. Edit norm over activation norm by layer.

## Cost

One smoke call and one production call. Worst case for the whole run $4.00, with the arithmetic written into `experiments/lw600/run47_calls.txt` before the production spawn. On a mechanical failure the builder stops and reports. Only the orchestrator authorises a rerun, under new file names.
