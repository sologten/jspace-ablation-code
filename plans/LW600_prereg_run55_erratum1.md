# LW600 Run 55 pre-registration, erratum 1 (after the blind audit of stage 1)

Written after stage 1 ran and after a blind audit of it (`lw600_audits/AUDIT_run55_results.md`, a Sonnet agent that saw the pre-registration, the code and the raw files, and none of the earlier discussion). The pre-registration is unchanged. Stage 2 has not run. Nothing below changes what stage 2 runs.

## 1. Mechanical check 1 was run on the wrong object

The pre-registration says: under the intact model, z for every PROP and LETYN statement agrees in sign with Run 45's clean pass and differs by at most 0.05, and if not, stop and report.

What the run checked: Run 45's clean pass, run again in the same container with Run 45's own rows and batches, against Run 45's stored values. That matched exactly (1,938 statements, largest difference 0.0000). It shows the model and the prompts are the same as in Run 45.

What it did not check: the INTACT arm of the lesion harness, which is the pass the lesioned arms were run beside. That pass differs from Run 45's clean pass by up to 0.491 in z. 55.5% of 1,267 statements differ by more than 0.05. No sign differs. The summary printed this as "reported, no rule" and printed "MECHANICAL: all pass".

Read literally, the check failed and the rule was to stop and report. The run went on to print labels. This file is the report.

Why the two passes differ: not established. The likely cause is that the harness groups the prompts into different batches from Run 45's, and in half precision the padding changes the logits a little. This has not been tested. Stage 2 adds one check that costs seconds: the harness's INTACT pass run once more with Run 45's batches. If that removes the difference, the cause is batching. If not, it is reported as unexplained.

Does it change a number: no. The auditor recomputed Reading 1 with the harness INTACT as the reference in place of Run 45's clean pass. HEAVY kept on U is 0.972 and HEAVY-ZERO 0.977, the same as printed. The units would be 515 in place of 517.

What the write-up says: the labels of stage 1 stand, with this note attached. The intact reference for the units and pairs is Run 45's clean pass. The lesioned arms come from the harness. Both references give the same labels.

## 2. The HEAVY label rests on pairs that include a named entity

The rule for Reading 1 counts a pair as "on U" when at least one of its two entities is in U. The label THE CHAIN HOLDS ON WHAT IT CANNOT NAME follows from the rule for both arms. The auditor split the pairs:

| Arm | Pairs on U | Pairs with both entities unnamed | kept on those | 95% interval |
|---|---|---|---|---|
| HEAVY (mean target) | 580 | 77 | 0.870 | [0.565, 1.000] |
| HEAVY-ZERO (zero target) | 1,221 | 578 | 0.983 | [0.940, 1.000] |

For HEAVY the lower end on the both-unnamed pairs is under the 0.60 the label needs. On that subset alone the label would have been INCONCLUSIVE. For HEAVY-ZERO nothing changes. U has 22 entities under HEAVY against a minimum of 20.

What the write-up says: the claim is strong under the zero target (51 unnamed entities) and thin under the mean target (22 unnamed entities, and it leans on pairs with one named partner). The stricter split is reported beside the pre-registered one wherever Reading 1 is cited.

## 3. "Holds" is a statement about ranking

Reading 1 is an AUC. It says the lesioned model still ranks true statements above false ones. It does not say the model's answers are kept. Under HEAVY the model says yes to 0.49 of the true statements and to none of the false ones. Under HEAVY-ZERO, 0.38. Reading 4 printed this. The write-up must give both in the same sentence.

## 4. Smaller points, all accepted

- The mask test is weak. Its AUC is 0.632 with an interval up to 0.719. 252 of the 1,375 pairs have identical masked text, which forces ties, and on the other pairs the AUC is 0.662. It was run on the intact model only. Four items state the property in their description. Leaving them out changes nothing (0.972, 0.977).
- Reading 1b's printed sentence ("as good on the entities it cannot name as on those it can") claims too much. The interval contains zero. That is no evidence of a difference. It is not evidence of equality.
- Reading 5's sentence for HEAVY-ZERO rests on one item (7 of 51 right against a threshold of 6). The write-up does not use it.
- The pairs for LETYN were not specified. The builder used same-letter pairs (79) and printed within-item pairs beside them. Only 34 fall in HEAVY's U. No claim is built on LETYN on U.
- CONTROL names every entity, so it is no control for a loss of naming. Only stage 2 supplies that.
