# LW600 Run 53 pre-registration, addendum 4 (Qwen's prefix check in production)

Written after both production calls of Run 53c finished, after reading the builder's report, and before any reading or label for Qwen was computed. The pre-registration and addenda 1 to 3 are unchanged except for the one check below, and only for Qwen.

## What the orchestrator has seen

Gemma: everything (all checks passed, all readings and labels printed). Qwen: the mechanical checks and nothing else. The builder kept Qwen's accuracies under the arms out of the report, and the orchestrator has not opened `results/lw600/run53c_summary.txt`. The number of Qwen items that change status in the shuffled layout (12 of 107) was reported. The accuracies were not.

## What happened

Qwen's production call ran to the end. Its written streams reproduce Run 52 item by item in all 36 conditions, and under BRIDGE-OUT they reproduce Run 34d item by item. The letter check passed (a letter is the most likely next token in 0.917 of rows, median letter mass 0.492, clean accuracy by choice 0.974, 75 kept items).

The prefix check of addendum 2 failed on its first line. The clean model's activations at the prefix positions of the choice prompts differ from those of the written prompts (largest absolute difference 0.5 at layer 24). In the smoke calls the same comparison was exactly zero. The difference between the two calls is the size of the batches: 12 rows in both streams in the smoke, 107 written rows against 156 choice rows in production. So on Qwen the unedited forward pass in 16-bit arithmetic depends on the size of the batch. Gemma's does not (exactly zero in production too).

Because the clean activations already differ in their last bits at the band's first layer, the lines for the edited arms fail too: the relative difference is under 0.005 at 0.41 to 0.43 of the prefix positions (median 0.006, 99th percentile 0.047, maximum 0.11 at layer 24), and the selected ten vectors are the same set at 0.88 to 0.95 of the positions.

For scale: in Qwen's smoke call, the written prompts against themselves in batches of a different size differed at the first band layer by a median of 0.003 to 0.011 and a 99th percentile of up to 0.10. The production difference between choice and written prompts is of that size.

## What the check becomes, for Qwen only

1. The smoke call of Run 53b stands as the test that the choice stream's prefix and edit are built correctly: with equal batch sizes the clean activations were exactly equal at every captured layer, and for every edited arm the relative difference at the band's first layer was under 0.005 at every prefix position with the same ten vectors selected at every position (334 of 334 and 358 of 358). Passed.
2. In production, at the band's first layer, the median and the 99th percentile of the relative difference between the choice prompts and the written prompts at the prefix positions are no more than twice the largest values the smoke call gave for written prompts against themselves in different batches (median 0.011, 99th percentile 0.10). So the lines are a median of at most 0.022 and a 99th percentile of at most 0.20, for every band and both targets. If a band fails, that band is UNREADABLE for Qwen.
3. Every Qwen label carries the note NOT BIT-MATCHED. The write-up says what it means: on Qwen the choice score and the written score of an item come from two runs of the same edit that differ as two batch sizes differ, and re-batching alone changes the right or wrong status of 12 of 107 items under the heavy ablation.

No other rule changes. The UNREADABLE rule on letter mass, the damage threshold, the readings and the labels are as pre-registered.

## What this costs in what can be claimed

- Per item, a difference between picking and writing on Qwen may be layout noise. Per band it does not lean either way. The addition of addendum 3 gives the size of the noise: the accuracy of the written stream in two layouts.
- This applies to every Qwen result of this project that compares two streams or two runs item by item. The write-up says so once, in its limits.

## Cost

No new call. Run 53 has cost $5.91 of its $11.00.
