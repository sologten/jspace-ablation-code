# LW600 Run 54 pre-registration

Written before any Run 54 code exists. The time at which this file is committed to the project folder is the record. It was written while the project computer was offline, went through one blind design audit (`lw600_audits/AUDIT_run54_design.md`) and an adversarial review written from the paper's side (`lw600_audits/D32_defender_reply.md`), and was revised after each, all before it was committed. This file is not edited after it is committed.

## Why this run

Run 49's result is a profile: with the paper's ablation and a mean target on layers 28 to 59, naming falls to 0.484 while recognition (0.993), repetition (1.00), word comprehension (0.97) and a matrix test answered by choice (21 of 30, as intact) hold. Its control was a random lesion matched on removed norm (0.0417 of the activation norm), and that control changed nothing at all.

A control that does nothing cannot answer the obvious objection. Naming may simply be the most fragile ability of the model. It needs one specific word with no support on the page, while recognition, repetition and a choice among options all have the answer in front of them. On that view a generic lesion strong enough to cost naming gives the same profile, and the profile says nothing about the J-space in particular. In patients too, trouble finding words is the least specific sign: it appears in every type of aphasia.

This run makes two generic lesions as damaging as the J-space ablation, measured by naming, and then gives them the same battery. One adds noise. The other removes information the way the J-space ablation does, in a random basis in place of the lens.

What exists already (searched in `experiments/lw600/` and `results/lw600/` on the project computer before this file was committed). Generic lesions matched on text damage exist, and they do not give the profile:
- A reset in a random basis (the project's `dis` control: at each position the k most active coordinates of a fixed random orthonormal basis are reset to their class mean), on the naming battery with chat means (Run 24): k 2, 8 and 16 leave naming at 1.000, 0.993 and 0.882, with text damage (KL on 300 chat texts) of 0.047, 0.286 and 1.161. The J-space ablation has naming 0.497 at KL 0.873. At k 16 the lettered answer format is already broken, and at k 8 the recognition margin kept is 0.64 (J-space ablation 0.90).
- A logit-lens ablation matched to the J-space ablation on KL (Run 25): naming 0.804, and the four-option lettered choice 0.771 (Run 44).
- On the two-step chat battery (Run 20, 105 two-step questions) the random-basis reset at k 2, 4 and 8 leaves written answers at 0.91, 0.89 and 0.87 while the share of the picked margin that is kept falls to 0.83, 0.71 and 0.57. The J-space ablation has written answers at 0.53 with 0.64 of the picked margin kept. The logit-lens control has 0.72 and 0.72.
So with matched text damage, generic lesions on this model hurt the lettered choice before they hurt naming, which is the reverse of the J-space ablation. On Gemma the logit-lens control matched on text damage gave the same profile as the J-space ablation (Run 5), so there the profile is not specific.

What does not exist, and what this run adds: a generic lesion matched on naming loss itself, which is the objection in its exact form, and the battery of Run 49 and the matrices of Run 50b under such a lesion. It also matches generic lesions to the paper's own zero target.

## Setup

Run 49's harness on Qwen3.6-27B, unchanged: prompts, generation loop (greedy, edit at every real position at every step), scoring, chat class means.

### The two generic lesions

- **RAND-NOISE.** Run 49's CONTROL arm with a larger alpha: a random direction at each position and layer, sized by the norm the J-space ablation would remove at that position, times alpha. The dose is the multiplier on the band's norm-matched alpha. Bands 28 to 59 and 48 to 59. For 28 to 59 the norm-matched alpha is Run 49's (0.358). For 48 to 59 it is found in the smoke call by the same calibration rule against LATE's realised removed norm.
- **RAND-BASIS.** The project's random-basis reset, unchanged (`_basis_edit` with alpha 1 and the rotation of seed 0): at each position and layer the k coordinates that are most active in a fixed random orthonormal basis are reset to their class mean. It is the mean-target ablation with a random basis in place of the lens and no skip rule. The dose is k. Band 28 to 59 only. (Run 24's numbers above are for 29 to 59.)

### Stage 1, the dose

On the 153 naming items only. The target is the J-space ablation's naming on that band in Run 49 (0.484 on 28 to 59, 0.719 on 48 to 59). On 28 to 59 there is a second target, the naming of the paper's own zero target there (0.268), and the same search finds a dose for it.

- RAND-NOISE: multipliers 2, 4, 8, 16 and 32. RAND-BASIS: k of 16, 24, 32, 48, 64 and 96.
- Then up to five more doses, each the geometric mean of the two that bracket the target, until naming is within 0.08 of the target.
- If every dose of the ladder gives naming above the target plus 0.08, two higher doses are added (RAND-NOISE 64 and 128. RAND-BASIS 144 and 216). If the lowest dose already gives naming below the target minus 0.08, two lower doses are added (RAND-NOISE 1.41 and 1. RAND-BASIS 12 and 8). For RAND-BASIS the geometric mean is rounded to a whole number.
- The damage-matched dose is the one whose naming is nearest the target, if it is within 0.10. If none is, the two doses that bracket the target both go to stage 2 (for 28 to 59 only) and the arm is reported as BRACKETED.
- The dose is chosen on a random half of the items (77 items, seed 54) and naming on the other half is reported, because the choice and the score would otherwise use the same items.
- At the chosen dose, naming is also run with two further random seeds.

### Stage 2, the battery

Each damage-matched arm (RAND-NOISE 28 to 59, RAND-NOISE 48 to 59 and RAND-BASIS 28 to 59 at the mean target's naming, and RAND-NOISE 28 to 59 and RAND-BASIS 28 to 59 at the zero target's naming) gets Run 49's parts A, B and D (word comprehension 30, sentence comprehension 30, repetition 30, connected text 20 plus two narratives, naming 153, recognition 153 in both orders) and Run 50b's matrices answered by choice (30). The arms on 28 to 59 also get Run 44's readers on the 153 naming items (four lettered options, written choice of two, verification) and Run 20's property choice and feeling-of-knowing readers, because those are the readers the draft's main table uses.

For the two arms on 28 to 59 at the mean target's naming, the short subtests, recognition and the matrices are run with one further random seed (for RAND-BASIS, the rotation of seed 1). A label that changes with the seed is reported as SEED-DEPENDENT.

The J-space ablation's numbers on the same bands are Run 49's and Run 50b's. The HEAVY arm is run again as an anchor on naming, the short subtests and the matrices.

## Judging

- The 22 connected texts of each damage-matched arm are rated for TAB's features by the same three blind judges as Run 49 (Claude Opus, Sonnet and Haiku, same rubric and instructions, majority of three). They are mixed with 77 texts of Run 49 that the judges rate again in the same batch (all 22 from HEAVY, all 22 from LATE, all 22 from HEAVY-ZERO and 11 from INTACT, drawn with seed 54), so that a judge cannot tell the arm from the batch. Reading 1's impairment counts for the J-space ablation are taken from this batch, not from Run 49's. Each judge's agreement with its own Run 49 ratings on the repeated texts is reported.
- Three blind raters of different models read the records as unnamed patients, in shuffled order with new codes: the five damage-matched arms, and Run 49's HEAVY, LATE and HEAVY-ZERO records again. Same instructions and label list as Run 49.
- Naming errors: every wrong naming reply of the two damage-matched arms on 28 to 59 and of HEAVY (Run 49), mixed and stripped of the arm, is coded by two blind judges of different models with the project's naming-error rubric (`results/lw600/run51_judge/PNT_coding_rubric_v1.md`, a third judge breaks ties).

## Readings

**Reading 1. At the same naming loss, is the rest of the profile the same?** Per damage-matched arm, against the J-space ablation it was matched to: the mean target of that band, or the zero target on 28 to 59. A dimension is WORSE UNDER THE GENERIC LESION if:
- repetition is lower by at least 0.15,
- word comprehension is lower by at least 0.15,
- sentence comprehension is lower by at least 0.15,
- recognition is lower by at least 0.10,
- matrices are lower by at least 4 of 30,
- the fluency rule says non-fluent while it does not for the J-space ablation, or the median text is under half as long as INTACT's,
- overall impairment is marked in at least 8 more of the 22 texts.

Labels:
- DIFFERENT PROFILE: at least two dimensions are WORSE UNDER THE GENERIC LESION.
- SAME PROFILE: none is.
- PARTLY DIFFERENT: exactly one is.

Dimensions on which the generic lesion is better by the same margins are listed beside the label. The arm's naming minus the target is reported with the label. If it is below the target by more than 0.05, a DIFFERENT PROFILE label carries the note that the generic lesion was the more damaged. If it is above by more than 0.05, a SAME PROFILE label carries the note that it was the less damaged. A BRACKETED arm gets a label only if both bracketing doses give the same one. Otherwise it is reported in words.

The arms on 28 to 59 matched to the mean target decide what the draft says about the mean target. The arms matched to the zero target decide what it says about the paper's own operator. The arm on 48 to 59 is reported beside them. It carries less weight, because the J-space ablation there shows little besides the naming loss.

**Reading 2. Are the naming errors of the same kind?** Shares of each error category for HEAVY and for each damage-matched arm on 28 to 59, with the difference in the share of related words and descriptions together (the two kinds that keep the meaning). If that share differs by at least 0.25 with a bootstrap interval, resampling items, that excludes 0, the errors are DIFFERENT IN KIND. A smaller difference is reported as NOT SHOWN DIFFERENT.

**Reading 3. What the raters call it.** The labels the three raters give the eight records, in words.

**Reading 4. The dose.** The dose of each damage-matched arm and its removed norm over the activation norm, against the J-space ablation's. In words. This is the size of a generic lesion that costs naming as much as resetting ten lens coordinates per position.

**Credences before the run** (labels are conditional on a damage-matched dose being found).
- A damage-matched dose within 0.10 is found: RAND-NOISE 28 to 59 0.70, RAND-NOISE 48 to 59 0.60, RAND-BASIS 28 to 59 0.75.
- RAND-NOISE 28 to 59 against the mean target: DIFFERENT PROFILE 0.60, PARTLY DIFFERENT 0.28, SAME PROFILE 0.12.
- RAND-BASIS 28 to 59 against the mean target: DIFFERENT PROFILE 0.70, PARTLY DIFFERENT 0.22, SAME PROFILE 0.08. (At k 16 the lettered format already breaks with naming at 0.882.)
- Against the zero target (naming 0.268), either kind: SAME PROFILE 0.35, DIFFERENT PROFILE with the generic lesion worse 0.35.
- Repetition under RAND-NOISE 28 to 59 at least 0.90: 0.45.
- Naming errors DIFFERENT IN KIND for RAND-NOISE: 0.45. For RAND-BASIS: 0.40.
- S = "the profile of Run 49 (naming lost, recognition, repetition and choice kept) is not what a generic lesion with that naming loss gives, for either kind of generic lesion tried here". Before 0.57. After DIFFERENT PROFILE for both kinds 0.80. After SAME PROFILE for either kind 0.10. Otherwise 0.45.

**What would change the draft.**
- DIFFERENT PROFILE for both kinds: the draft says what generic lesions with the same naming loss also break, and that the J-space ablation does not break it. The profile is then evidence that the J-space ablation is more selective than noise and than the same reset in a random basis, at equal naming loss, and the draft gives the doses. It is not evidence that no other lesion gives the profile.
- SAME PROFILE for either kind: the draft says that naming goes first under that kind of generic lesion of this model once it is strong enough, that the profile is therefore not evidence about the J-space in particular, and that what remains is a statement about dose (Reading 4). The paper's zero-target ablation, its models and its tasks are not tested here. So the draft says only that the paper's dissociation between generation and classification lacks a damage-matched control, and that such a control reproduces this replication's profile.
- Anything else: the draft lists the dimensions one by one for each kind and claims no more.
- For the paper's own operator: if a generic lesion matched to the zero target's naming gives the SAME PROFILE as the zero target, the draft says that on this model the paper's ablation is not distinguishable, on this battery, from a generic lesion of equal naming loss. If the profiles differ, the draft says how.

## Mechanical checks

- RAND-NOISE at multiplier 1 on 28 to 59 reproduces Run 49's CONTROL naming item by item (153 of 153). The HEAVY anchor reproduces Run 49's naming item by item (0.484) and Run 49's short subtests.
- The INTACT and HEAVY matrices scores reproduce Run 50b's (21 of 30 each, same items).
- RAND-BASIS at k 8 and k 16 on layers 29 to 59 reproduces Run 24's naming item by item (0.993 and 0.882) on the smoke call's sample.
If any fails: mechanical failure, stop and report.

## Reported without a rule

Naming at every dose of stage 1 (the dose curves). Removed norm over activation norm at every dose. Repeated 3-gram share and function-word share of the texts. Overlap of failed naming items between HEAVY and each damage-matched arm, against the overlap expected by chance. Naming under the further seeds.

## Cost

One smoke call and one production call. Worst case $9.00 for the run, with the arithmetic written into `experiments/lw600/run54_calls.txt` before the production spawn. If the smoke call's timings put the worst case above $9.00, the builder stops and reports before the production spawn. On a mechanical failure the builder stops and reports. Only the orchestrator authorises a rerun, under new file names.
