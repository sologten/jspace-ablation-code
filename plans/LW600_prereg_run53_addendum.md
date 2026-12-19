# LW600 Run 53 pre-registration, addendum 1

Written after the pre-registration was committed (2026-12-03 08:04 UTC) and before any Run 53 code, foil file or model call exists. The time at which this file is committed to the project folder is the record. The pre-registration is unchanged.

## What this settles

The pre-registration takes the NEAR foils from the Run 22 item file (`fbp_disp` for the answer, `bp` for the bridge). A check of the item sources, made before any code was written, showed that this file does not cover every two-step item of the harness. The harness draws its two-step prompts from the paper's two released files (`lens-eval-multihop.json`, 93 items, and `probe-swap.json`, 90 items, 149 different prompts together). Of these, 97 have an entry in the Run 22 file. 13 more are in the paper's swap file, which gives for each item the paper's own alternative intermediate (`swap_to`) and the answer under it (`swap_answer`). 39 are in neither.

## Rules

1. For an item with an entry in the Run 22 file: as pre-registered.
2. For an item without one that is in the paper's swap file: the NEAR foil of the answer is the paper's `swap_answer`, and the NEAR foil of the bridge is the paper's `swap_to`. These were fixed by the paper's authors.
3. An item in neither file has no NEAR foil. It is left out of CH2, CH2-SB, CH1, CHB and W2R, and it cannot be a kept item. It stays in W2, W1 and W2-8, which are reported for all items as before.
4. The SAME-BRIDGE foil is written and checked, as pre-registered, for the 110 items of rules 1 and 2.
5. CH1 and CHB need the second-hop and first-hop prompts, which exist only for items with a Run 22 entry. For the 13 items of rule 2 they are not run.
6. Accepted forms for the eight-token score: the Run 22 `accept` list where the item has one, otherwise the paper's answer string alone.
7. Foils are matched to the harness's items by the exact text of the prompt.

Nothing else changes: streams, arms, bands, scores, readings, labels, mechanical checks and cost cap are those of the pre-registration. The requirement of at least 40 kept items per model stands.
