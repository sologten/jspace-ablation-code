# LW600 Run 53 pre-registration

Written before any Run 53 code exists. The time at which this file is committed to the project folder is the record. It was written while the project computer was offline, went through one blind design audit and a confirmation pass (`lw600_audits/AUDIT_run53_design.md`) and an adversarial review written from the paper's side (`lw600_audits/D32_defender_reply.md`), and was revised after each, all before it was committed. This file is not edited after it is committed.

## Why this run

The paper's section 3.3 says the J-space mediates internal reasoning. Its evidence there is an exchange of the bridge's lens coordinates. Its section 3.5 ablation lists multi-hop questions among the tasks that fall and multiple-choice questions among the tasks that survive.

Runs 46, 48 and 52 put the paper's two-step questions through that ablation and scored written answers. Run 49 found that the same ablation with a mean target leaves the model able to recognise what it can no longer name (on layers 28 to 59, naming 0.484 and recognition 0.993). So a fall in written two-step answers has two readings.

- The step is lost. The ablation removes what the model needs to work the answer out.
- The word is lost. The model still works the answer out and cannot write it.

This run asks the paper's own two-step questions with the answer offered as one of two options, and it reads the state at the place where the answer would be written.

What a result can and cannot show, stated before the run:
- An answer that is picked (PICKED below) is what section 3.5 already predicts for a choice format, and a choice can be made by checking each option backwards. By itself it says the information survives. It does not say the forward step was done.
- It bears on the step only together with two more things measured here: the state at the answer position still ranks the answer above a close foil (W2R, which no backward check can reach), and a random lesion that costs written answers as much does not leave the choice equally intact (RAND-DM).
- A third arm removes the bridge's own lens coordinates (BRIDGE-OUT), which is the content section 3.3 says the step runs through.

The open case is Gemma's early band (24 to 38), where the mean-target ablation costs written answers and the earlier runs could not say why.

What exists already (searched in `experiments/lw600/` and `results/lw600/` on the project computer before this file was committed):
- Run 20, part C, put a chat version of these two-step questions (105 items, among 215 questions) through the mean-target ablation on Qwen, on layers 29 to 59, 24 to 49 and four other bands, with the answer written (up to 32 tokens) and picked by letter. On 29 to 59 the written answer was right for 0.609 of the 215 (intact 0.963) and the picked answer for 91.2% (intact 93.5%), with 0.75 of the picked margin kept. The bridge was picked for 100% and named for 0.648 (intact 0.906). The picked margin fell further on the two-step question than on the same question with the bridge given (2.74 against 1.17, difference 1.57 [1.04, 2.14]). That difference was larger than under a logit-lens ablation matched on text damage (by 1.20 [0.72, 1.74]), and on layers 24 to 49 it was larger than under both matched controls (the logit-lens ablation and a reset in a random basis).
- So on Qwen with the mean target the main fact is known: the answer is picked where it is often not written, and the picked margin still shows a cost that is specific to the two-step question.
- Runs 34, 46, 48 and 52 use the paper's own completion prompts by layer band and score written answers by first token only.

What does not exist, and what this run adds: the paper's own prompts with the answer offered, by layer band. The paper's zero target with the answer offered. Any choice reading on Gemma, where the early band is the open case. A foil that shares the bridge. Controls matched on the damage to written answers. The reset of the bridge's own coordinates read by choice.

## Setup

Run 52's harness on Qwen3.6-27B and on Gemma-3-27B-it, unchanged: the paper's two-step items, operator (the ten most active lens vectors at each position, skipping those of the clean model's ten likeliest next tokens), class means, random control, batching.

Bands. Qwen: 24 to 39, 40 to 47, 24 to 47, 48 to 59, 28 to 59, 24 to 59. Gemma: 24 to 38, 39 to 57, 47 to 57, 24 to 57.

### Arms

On every band: L0 mean (the mean target), L0 zero (the paper's operator), rand_raw (the control, matched on removed norm as before).

RAND-DM, on four bands (Qwen 48 to 59 and 28 to 59, Gemma 24 to 38 and 39 to 57), in two kinds:
- noise: rand_raw at 2, 4, 8 and 16 times its norm.
- removal: the project's random-basis reset (Run 15's control, `_basis_edit`). At each position the k coordinates that are most active in a fixed random orthonormal basis are reset to their class mean. It is the mean-target ablation with a random basis in place of the lens. k is 8, 16, 32 and 64. This is Run 54's RAND-BASIS.
For each kind, the damage-matched control of a band is the dose whose p2 is nearest the mean target's p2 on that band, if it is within 0.15. If none is, the band has no damage-matched control of that kind and the two nearest doses are reported.

BRIDGE-OUT, on three bands per model (Qwen 24 to 39, 40 to 59, 24 to 59, which are Run 34d's. Gemma 24 to 38, 39 to 57, 24 to 57): Run 34d's operator, unchanged. The lens coordinates of the bridge's own forms are reset to Run 34d's mean at every position, and nothing else is touched. On Gemma, where Run 34d was not run, the bridge's forms and the means are built by Run 34d's rule from Gemma's own clean passes in the same call, before any edited pass. Gemma's BRIDGE-OUT numbers have no anchor and are reported without a label.

### Streams

Written answers:
- W2 and W1, as in Run 52: the two-step prompt and the second hop with the bridge named, scored by first token. Used for the reproduction check and reported beside everything.
- W2-8: the two-step prompt, eight written tokens, greedy, edit at every position at every step. SAID8 as in Run 52b: one of the answer's accepted forms appears as a whole word, case ignored, accents folded. Run on the clean model, the mean target, the control, RAND-DM and BRIDGE-OUT.

Read at the answer position, no extra call:
- W2R: at the last position of W2, the logit of the answer's first token minus the logit of the NEAR foil's first token. Right if above 0. The same against the SAME-BRIDGE foil is reported beside it.

Answered by choice. The prompt is the item's own prompt, unchanged, followed by two options and a fixed last line:

```
{the item's prompt}
A. {option}
B. {option}
The correct completion is option
```

The choice prompt is assembled from tokens: the token sequence of the item's prompt exactly as W2 uses it, followed by the tokens of the appended lines. This keeps the prefix identical whatever the tokenizer does at the join.

The score reads the logits of the two letter tokens (" A" and " B") at the last position. Each item is run in both orders.

- CH2: the two-step prompt with the answer and the NEAR foil.
- CH2-SB: the two-step prompt with the answer and the SAME-BRIDGE foil.
- CH1: the second-hop prompt (bridge named) with the answer and the NEAR foil.
- CHB: the first-hop prompt (`bridge_cloze`) with the bridge and a NEAR foil for the bridge.

### Foils (fixed before any model call)

Written to `experiments/lw600/data/run53_foils_v1.json` and not changed after the first model call.

- NEAR foil for an answer: the item file's `fbp_disp`, the answer that the item's alternative bridge `bp` would give. The alternative bridges were picked by hand for Run 22 (for example Peru for Brazil, which gives "Pacific Ocean" against "Atlantic Ocean"). So this foil is the right answer for a similar but different bridge, and it was fixed long before this run.
- NEAR foil for a bridge: the item file's `bp`.
- SAME-BRIDGE foil: the answer to a different question about the same bridge (for a capital, the country's best-known city that is not its capital). Association with the bridge and with the cue favours this foil as much as the answer. These are new. They are written by a language model that sees the item file and no output of the models under test, and checked by a second one that did not write them.

Automatic checks on every foil: it is not an accepted form of the answer or of the bridge, it does not appear in the prompt, and its first token differs from the first token of the option it stands against in both tokenizers. The second model flags any foil that is arguably a correct answer or not of the right kind. An item with a failed or flagged foil is dropped from the streams that use that foil.

### Scores

- For a choice stream, an item and an arm: m is the logit of the correct letter minus the logit of the other letter, summed over the two orders. The item is right by choice if m is above 0. A lean to one letter cancels. Chance is 0.5. Reported beside every choice score: the strict score (the correct letter has the higher logit in both orders) and the median of P(" A") + P(" B").
- Kept items, per model: clean-correct on W2-8 (SAID8) and right by choice on CH2 under the clean model. W2R is computed on all kept items, and the subset that is also clean-correct by first token is reported beside it. CH1 and CHB numbers use the kept items that also have a matched one-step row and are right on that stream under the clean model.
- Per band and arm, on the kept items:
  - p2 is W2-8 accuracy over W2-8 accuracy under the control. The first-token version is reported beside it.
  - c2 is (CH2 accuracy minus 0.5) over (CH2 accuracy under the control minus 0.5). c2sb, c1 and cB are the same on CH2-SB, CH1 and CHB. w2r is the same on W2R.
  - G is c2 minus p2. R is (c2 minus p2) over (1 minus p2), the share of the written loss that choice recovers. Paired bootstrap over items, 95%, for both.
  - Among the kept items that are right on W2-8 under the control and wrong under the arm: the count and share that are right by choice under the arm.
- Under BRIDGE-OUT, p2, c2 and cB use the clean model in place of the control (accuracy over clean accuracy, and accuracy minus 0.5 over clean accuracy minus 0.5).
- A band has damage if p2 under the mean target is 0.70 or less. A band with p2 above 0.70 and at most 0.85 is SLIGHT and gets no label.

## Readings

Every label is computed twice, once for the mean target and once for the zero target (the paper's operator), and both are printed in the same table. What the draft says about the mean target rests on the first. What it says about the paper's operator rests on the second. RAND-DM is matched to the mean target only.

**Reading 1. Is the answer picked where it cannot be written?** Per band with damage:
- PICKED WHERE IT CANNOT BE WRITTEN: c2 at least 0.85, R at least 0.75, and the lower end of R's interval above 0.25.
- LOST EITHER WAY: R at most 0.25 and the upper end of R's interval below 0.75.
- Otherwise PARTLY.

Per model:
- THE WORD, NOT THE STEP: every band with damage is PICKED WHERE IT CANNOT BE WRITTEN.
- THE STEP: at least one band with damage is LOST EITHER WAY, and in that band c1 and cB are both at least 0.75 (both hops can still be picked and the two-step answer cannot).
- LOST WITH THE HOPS: at least one band is LOST EITHER WAY, and every such band has c1 or cB below 0.75.
- Otherwise MIXED.
If a model has no band with damage, Reading 1 is not applicable for it. UNREADABLE bands (see the mechanical checks) are left out of the per-model rules.

The label of Gemma's early band (24 to 38) is also reported by itself, because it is the open case.

**Reading 2. Is the answer still ahead where it would be written?** w2r per band with damage, in words, with this rule for the draft: w2r at least 0.75 is AHEAD AT THE ANSWER POSITION, w2r at most 0.25 is NOT AHEAD. For a model, AHEAD means AHEAD AT THE ANSWER POSITION in at least half of its bands with damage, and NOT AHEAD means NOT AHEAD in at least half. If at least 20 kept items have both first tokens skipped, AHEAD also requires w2r at least 0.75 on those items alone. If fewer do, an AHEAD label carries the note UNEQUAL PROTECTION NOT EXCLUDED. Stated limit: at that position the paper's rule skips the answer's own lens vector whenever the answer is among the clean model's ten likeliest next tokens, and skips the foil's only if the foil is too. The share of items where both are skipped is reported, with w2r on those items alone.

**Reading 3. Is it the operator or the damage?** On each RAND-DM band that is PICKED, for each kind that has a damage-matched control:
- SPECIFIC TO THE OPERATOR: c2 under the damage-matched control is at least 0.20 below c2 under the mean target, with the paired interval of the difference above 0.
- NOT SPECIFIC: the two are within 0.10.
- Otherwise UNCLEAR.
A band is SPECIFIC only if it is SPECIFIC against both kinds, and NOT SPECIFIC if it is NOT SPECIFIC against either.

**Reading 4. Does the choice need the bridge's lens coordinates?** Per BRIDGE-OUT band: p2, c2 and cB.
- NOT NEEDED FOR THE CHOICE: c2 at least 0.85 and cB at least 0.85 in every BRIDGE-OUT band of the model (Qwen only).
- NEEDED: c2 at most 0.50 in at least one.
- Otherwise in words.

**Reading 5. The paper's own operator.** The zero-target labels of Reading 1, in words. On Qwen's early bands (24 to 39 and 24 to 47) Run 52 found the paper's pattern under the zero target. The question here is whether the answer is still picked there.

**Reading 6. Foil and format.** c2sb beside c2, and the strict score beside the summed one, in words.

**Credences before the run.**
- Qwen has at least one band with damage by the eight-token score: 0.85. Given that: THE WORD, NOT THE STEP 0.55, MIXED 0.35, THE STEP 0.05, LOST WITH THE HOPS 0.05. (Run 20's chat version gave 91.2% picked on 29 to 59.)
- Gemma: THE WORD, NOT THE STEP 0.15, MIXED 0.40, THE STEP 0.20, LOST WITH THE HOPS 0.25. Early band (24 to 38) alone: PICKED 0.40, PARTLY 0.35, LOST EITHER WAY 0.25.
- AHEAD AT THE ANSWER POSITION in at least half of Qwen's bands with damage: 0.55.
- A damage-matched control is found on Qwen 48 to 59: 0.60. Given that and PICKED: SPECIFIC 0.55, NOT SPECIFIC 0.20. (In Run 20's chat version the random-basis reset lowered the picked margin while written answers held.)
- NOT NEEDED FOR THE CHOICE on Qwen: 0.75.
- W = "under the ablation with a mean target, the state at the answer position still ranks the answer above the close foil while the answer cannot be written". Qwen before 0.55. After THE WORD with AHEAD: 0.80. After THE WORD with NOT AHEAD: 0.25. After MIXED: 0.45. After THE STEP: 0.10. After LOST WITH THE HOPS: 0.10. Gemma before 0.27, then 0.70, 0.20, 0.33, 0.08, and 0.10 after LOST WITH THE HOPS.

**What would change the draft.**
- THE WORD, NOT THE STEP with AHEAD and SPECIFIC: the draft says that under the paper's ablation the model still works out the two-step answer and can pick it, that a random lesion costing written answers as much costs the choice too, and so what the ablation removes is the writing of the answer.
- PICKED but NOT SPECIFIC: the draft says the choice survives any damage of this size. The fall in written answers under the paper's ablation is then no evidence about the step either way, and this run does not single out the J-space.
- THE STEP on Gemma's early band: the draft says that on Gemma the early J-space carries something the working-out needs, that the route-to-words account is Qwen's, and what the lens reads there has to be explained in the paper's terms for that model.
- LOST WITH THE HOPS on a band: the draft says the ablation removes the facts themselves on that band, which is neither the paper's reading nor ours.
- THE STEP on Qwen in any band, or NEEDED under BRIDGE-OUT: the draft's account of the late layers as a route to words does not cover two-step answers, and the draft says so.

## Reported without a rule

- Everything under the zero target and under the control. Raw accuracies for every stream.
- For CH2 on the clean pass, the share of the bridge's positive lens coordinate, summed over the band's layers and all positions, that sits at cells where one of its own forms is among the ten vectors the ablation selects (Run 46's measure, which gave 0.171, 0.265 and 0.279 on Qwen's 24 to 39, 40 to 47 and 48 to 59 for the written prompts).
- The share of ablated cells at the appended positions where a letter token's lens vector was skipped, and removed norm over activation norm at the appended positions apart from the prefix, per arm and band.
- Removed norm over activation norm per arm, band and stream.

## Mechanical checks

- W2 and W1 reproduce Run 52 item by item for every band and arm on Qwen. On Gemma they reproduce Run 52's production call with at most 3 differing items and at most 0.03 difference in accuracy per condition. Under BRIDGE-OUT on Qwen they reproduce Run 34d item by item on the items and streams Run 34d scored.
- For the clean model and the L0 arms, activations at the prefix positions of CH2 equal those of W2 (largest absolute difference below 1e-3 in the model's dtype), except at the last prefix position under the mean target, where the position class differs (last in W2, interior in CH2). The difference there is reported.
- The letter tokens are single tokens in each tokenizer.
- Under the clean model CH2 accuracy is at least 0.85 on the items that are clean-correct on W2, the median of P(" A") + P(" B") is at least 0.5, and at least 40 items are kept per model.
- A band where CH2 accuracy on the kept items under the control is below 0.85, or where the median of P(" A") + P(" B") under the mean target is below 0.3, is UNREADABLE for that model and gets no label.
If any of the first four fails: mechanical failure, stop and report.

## Cost

One smoke call and one production call per model. Worst case $5.00 per model, $10.00 for the run, with the arithmetic written into `experiments/lw600/run53_calls.txt` before each production spawn. On a mechanical failure the builder stops and reports. Only the orchestrator authorises a rerun, under new file names.
