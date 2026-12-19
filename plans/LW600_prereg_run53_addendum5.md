# LW600 Run 53 pre-registration, addendum 5 (Run 53e: two controls asked for by the blind audit)

Written after Run 53's results for both models were read and after its blind audit (`lw600_audits/AUDIT_run53.md`, an Opus agent that saw the pre-registration, the code and the raw files). The pre-registration and addenda 1 to 4 are unchanged, and the labels of Run 53 stand as printed. The time at which this file is committed to the project folder is the record.

## What the audit found that this run answers

1. **The skip rule shields the correct letter and not the wrong one.** The paper's edit never removes the lens vectors of the clean model's ten likeliest next tokens at a position. At the choice position the correct letter is the clean model's favourite, so its vector is always spared. The wrong letter is usually outside the ten (its clean probability is under 0.001 in 77% of Gemma's rows and under 0.01 in 48% of Qwen's), so the edit may remove it where it is active. That could raise the choice score under the ablation for a reason that has nothing to do with what the model has worked out. The saved files cannot say how often it happened. The random controls have no skip rule, so the asymmetry also favours any SPECIFIC label.

   The same shield covers the written answer: its first token is the clean model's favourite at the answer position and is spared there. So the comparison between writing and picking is even in this respect. What is uneven is the correct letter against the wrong letter.

2. **Nothing measures what the choice is worth without the prompt.** Many NEAR foils differ from the answer in ways that do not need the first step. The run has no baseline for how well the options alone give the answer away.

The audit's other findings need no run and are carried into the write-up: Qwen's zero-target model label depends on which target decides "damage" (MIXED by the code's reading, THE WORD, NOT THE STEP by the literal rule), two Gemma zero-target bands are labelled with almost no probability on the letters (0.261 and 0.003), the replaced checks of addenda 2 and 4 were written while summaries with arm accuracies were on disk, the control removes two to four times the mean target's norm, and the only SPECIFIC comparison uses a control whose letter mass is 0.369.

## What is run

Both models, the code, items, foils, batches and seeds of Run 53c. New file names (`run53e_*`, app `lw600-r53e`).

**Arm BOTH-SPARED.** The mean-target edit exactly as in Run 53, with one change: at every position of the appended lines (the two option lines and the final line), the lens vectors of both letter tokens are added to the list of spared vectors. Nothing else changes, and the prefix positions are edited as before. Streams CH2, CH2-SB, CH1 and CHB. Bands: every band that was damaged under the mean target in Run 53 (Gemma 24 to 38, 39 to 57, 47 to 57 and 24 to 57. Qwen 48 to 59, 28 to 59 and 24 to 59).

**Arm BOTH-SPARED under the zero target**, the same bands, reported beside it.

**Options alone.** The clean model with no prompt: only the two option lines and the final line, both orders, for every choice stream's rows. No edit.

**Recorded this time:** for every row of CH2 under the Run 53 edit and under BOTH-SPARED, whether each letter's vector was among the ten most active at the final position at each band layer, and whether it was spared or removed. This gives the number the audit could not compute.

## Scores and labels

c2, c2sb, c1, cB and letter mass as in Run 53, against the same control (Run 53c's values for the control and for the Run 53 edit are reused; the Run 53 edit is run again on one band per model as a reproduction check).

For each model and band, with the paired item bootstrap on c2 under BOTH-SPARED minus c2 under the Run 53 edit:

- PICKED WITH BOTH LETTERS SPARED: the band meets Run 53's rule for PICKED WHERE IT CANNOT BE WRITTEN with c2 taken under BOTH-SPARED.
- THE SHIELD HELPED: c2 under BOTH-SPARED is at least 0.10 below c2 under the Run 53 edit with an interval that excludes 0. Reported with what remains.
- Both can hold for a band. If the band no longer meets the PICKED rule, the write-up withdraws PICKED for that band.

Options alone: accuracy by the summed score for each stream with its interval. If it is above 0.65 for a stream, the write-up says that the options give part of the answer away without the prompt on that stream, and gives the choice scores under the ablation next to it.

## Stated before the run

- PICKED WITH BOTH LETTERS SPARED in every band of both models: 0.75.
- THE SHIELD HELPED in at least one band: 0.25.
- Options alone above 0.65 on CH2: 0.20. On CH2-SB: 0.15.
- The wrong letter's vector was removed at the final position in more than a tenth of the rows, in at least one band: 0.50.

## What each outcome would change

- PICKED WITH BOTH LETTERS SPARED everywhere: the audit's first finding does not explain the result. The write-up says so and keeps the labels.
- THE SHIELD HELPED in a band: the choice score of Run 53 in that band was raised by the edit removing the wrong letter. The write-up uses the BOTH-SPARED score for that band.
- Options alone well above chance: the choice reading is weaker than it looks on that stream, and the write-up leans on the streams where it is not.

What this run does not answer: whether picking the answer over a near foil needs the two steps, or can be done with one association from a word of the prompt. The same-bridge foils test the second step only. The write-up says this in its limits and does not call the choice score a measure of the step.

## Mechanical checks

- The Run 53 edit, run again on one band per model (Gemma 24 to 38, Qwen 28 to 59), reproduces Run 53c's choice scores item by item.
- Under BOTH-SPARED no letter vector is removed at an appended position (count must be 0).
- Options-alone prompts contain no token of the item's prompt.

## Cost

One production call per model, no smoke call (the code path is Run 53c's with a longer spared list at some positions. A CPU test must show that the spared list changes only at appended positions and only by the two letters). Worst case $2.00 for both, arithmetic in `experiments/lw600/run53e_calls.txt` before each spawn. Run 53 has cost about $6 of its $11.
