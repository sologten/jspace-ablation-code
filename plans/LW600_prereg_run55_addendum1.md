# LW600 Run 55 pre-registration, addendum 1 (stage 2: the doses, and three additions that are not pre-registered)

Written after stage 1, after its blind audit and erratum 1, and before any code of stage 2. The pre-registration is unchanged. The time at which this file is committed to the project folder is the record.

## What the orchestrator has seen

Stage 1 of this run in full. From Run 54: only `results/lw600/run54_dose.json` (written 09:15:53 UTC), which holds the matched doses with their naming scores and removed norm. No reader score of Run 54's stage 2.

## Stage 2 as pre-registered

The two generic lesions of Run 54 on layers 28 to 59 at the doses matched to the mean target's naming (0.484 on Run 49's 153 items):

| Arm | Lesion | Dose | Naming at that dose (153 items) | Removed norm |
|---|---|---|---|---|
| NOISE-M | size-matched random push (`mms`), alpha 0.358206 times 8.0 | multiplier 8.0 | 0.451 | 0.252 |
| BASIS-M | random-basis reset (`dis`), seed 0 | k 19 | 0.503 | 0.122 |

For comparison, the J-space ablation's removed norm on this band is 0.040. Reading 3 is computed for these two arms against HEAVY exactly as written in the pre-registration. Every number is also given on the strict split of erratum 1 (pairs in which neither entity is named), beside the pre-registered pairing.

## Addition A (not pre-registered): the same against the zero target

The audit showed that stage 1's result is solid under the zero target (51 unnamed entities) and thin under the mean target (22). So the two generic lesions are also run at the doses Run 54 matched to the zero target's naming (0.268):

| Arm | Lesion | Dose | Naming at that dose | Removed norm |
|---|---|---|---|---|
| NOISE-Z | `mms` | multiplier 8.7241 | 0.333 | 0.268 |
| BASIS-Z | `dis`, seed 0 | k 21 | 0.216 | 0.125 |

Reading 3z applies Reading 3's rule with HEAVY-ZERO in the place of HEAVY: kept on U for PROP type D under the generic lesion, on its own U and on the items it shares with HEAVY-ZERO's U. A difference from HEAVY-ZERO of at least 0.25 with an interval that excludes 0 is SPECIFIC (descriptive). An interval within plus or minus 0.15 is NOT SPECIFIC (descriptive). Otherwise UNCLEAR. The word "descriptive" stays on the label wherever it is cited.

For all four generic arms the table also gives: entities named, hits and false alarms, the share of probability on yes or no at the first token, and LETYN kept. If under a generic lesion less than 0.50 of the probability is on yes or no for more than half of the statements, the arm is reported as FORMAT BROKEN and its kept is not read as a judgement.

## Addition B (not pre-registered): is the early band's dent specific?

Stage 1's later analysis found that the ablation on layers 24 to 39 lowers kept for PROP type D to 0.905 (difference from intact −0.095 [−0.160, −0.041]) with every entity still named. No control on that band was run. Three are added, all with the mean target and on layers 24 to 39:

- EARLY-N: the size-matched random push (`mms`, k 10) with alpha calibrated on this band by the same rule and code that gave CONTROL its alpha on 28 to 59 (Run 49's rule: removed norm within 10% of the ablation's on the same band, measured on Run 20's 100 chat-wrapped neutral texts).
- EARLY-B10: the random-basis reset (`dis`, seed 0) with k 10, the same number of directions per position as the ablation.
- EARLY-B19: the same with k 19, the dose that matches the ablation's naming loss on 28 to 59.

Reported for each, beside EARLY: removed norm, entities named, kept for PROP type D and type N on all pairs, LETYN kept, hits and false alarms, and the difference EARLY minus the control in kept D with the item bootstrap.

Rule, fixed here. The early dent is called SPECIFIC TO THE J DIRECTIONS (descriptive) if EARLY's kept D is lower than the kept D of every control whose removed norm is at least EARLY's, each with an interval that excludes 0, and there is at least one such control. It is called NOT SPECIFIC (descriptive) if some control with removed norm no larger than twice EARLY's has kept D as low as EARLY's or lower (the interval of the difference includes 0 or lies above it). Otherwise UNCLEAR. A control with a smaller removed norm than EARLY's that leaves kept D intact shows nothing and is reported as such.

## Addition C: the check of erratum 1

The harness's INTACT pass is run once more with Run 45's rows and batches. Reported: the largest difference in z from Run 45's clean pass and the share above 0.05. If the difference disappears, the cause of erratum 1's gap is batching. If not, it is reported as unexplained. No label depends on it.

## Stated before the run

- SPECIFIC against NOISE-M 0.60. NOT SPECIFIC 0.15.
- SPECIFIC against BASIS-M 0.50. NOT SPECIFIC 0.20.
- A generic arm is FORMAT BROKEN: 0.30 for the noise arms, 0.20 for the basis arms.
- Reading 3z SPECIFIC (descriptive) against both zero-matched arms 0.50.
- Addition B: SPECIFIC TO THE J DIRECTIONS 0.30. NOT SPECIFIC 0.40. UNCLEAR 0.30.
- Addition C: the gap disappears 0.80.

## What each outcome would change

- SPECIFIC in Reading 3 and 3z: the draft may say that a generic lesion with the same loss of naming does not leave the judgement in place, so the split between the name and the judgement belongs to the J-space ablation and not to damage of that size.
- NOT SPECIFIC: the draft says that any lesion that takes the name leaves the yes or no ranking, and the result of stage 1 says nothing about the J-space in particular.
- Addition B SPECIFIC: the draft reports a small causal effect of the early band's J-space on a judgement that has to work an entity out from its description, with naming untouched. That is evidence for the paper's reading of the early band, and it is stated as such. NOT SPECIFIC: the early dent is damage of that size, and the early band has no specific effect in any of this project's tests on this model.

## Cost and files

One production call, as pre-registered, under stage 2's own file names. No smoke call is needed if the code of stage 1 is reused unchanged apart from the list of arms (a CPU test of the new arm specifications is required). Worst case for stage 2: $2.00, written with its arithmetic into `experiments/lw600/run55_calls.txt` before the spawn. Stage 1 cost about $0.90. The run's cap stays $4.00.
