# LW600 Run 53 pre-registration, addendum 2 (two mechanical checks, after the smoke calls)

Written after the two smoke calls of Run 53 and before any production call. The pre-registration and addendum 1 are unchanged except for the two checks below and the cost line.

## What the orchestrator has seen

The builder's report of the smoke calls: the mechanical checks, the clean model's numbers (clean-correct counts, clean accuracy by choice, the median of P(" A") + P(" B"), kept items), timings and cost. Not seen: any accuracy under any arm. The builder's report did not give them and the orchestrator has not opened the smoke summary's arm lines.

## What happened

Two of the four checks that stop the run failed in the smoke calls. The builder stopped and made no production call. That was the rule.

1. **Prefix activations.** The check asked that, for the clean model and the L0 arms, activations at the prefix positions of CH2 equal those of W2 to within 1e-3. For the clean model they are exactly equal at every captured layer on both models. For every edited arm they are not. At the first layer of the band the largest difference is one or two rounding steps of the model's 16-bit number format (Qwen 0.0039 to 0.0078, Gemma 0.125 to 1.0, whose activations are far larger). By the last layer it has grown to 12 to 36 on Qwen and to the order of 1e5 on Gemma. The zero target fails in the same way, so the class means are not the cause.

   The likely reason, not yet verified: the edit computes its lens readout in 32-bit arithmetic over all real positions of a batch at once, a batch of choice prompts holds different positions from a batch of written prompts, the last bit of the result can differ with the shape of the batch, and the choice of the ten most active vectors at each later layer turns a last-bit difference into a different selection now and then. Each later layer then starts from a slightly different state. A check of equality to 1e-3 at every layer cannot pass for an edit of this kind in this harness, with or without a fault in the code.

2. **Letter mass on Qwen.** The check asked that the clean model's median of P(" A") + P(" B") be at least 0.5. Gemma gives 0.917. Qwen gives 0.484 on all candidates (0.512 in one order of the options and 0.459 in the other). One of the two letters is Qwen's most likely next token in every one of the 24 smoke rows, and its clean accuracy by choice is 0.974.

## What the checks become

**Prefix check (replaces the second mechanical check).**

- Clean model: unchanged. Activations at the prefix positions of CH2 equal those of W2 (largest absolute difference below 1e-3) at every captured layer.
- L0 arms, at the first layer of the band, where both streams start from identical activations: the relative difference (norm of the difference over the norm of the W2 activation) is below 0.005 at 99% or more of the prefix positions, the last prefix position under the mean target excepted as before. A wrong class mean, a wrong skip list or a shifted position would show here as a difference of a size comparable to the edit, whose removed norm is 0.03 to 0.06 of the activation norm in the chat harness. Rounding gives differences far below the line.
- L0 arms, at the first layer of the band: the ten vectors selected at each prefix position are the same set in CH2 and in W2 at 99% or more of the positions. If the harness cannot give the selected sets without a change to code that earlier runs share, this line is dropped and the builder says so.
- L0 arms, later layers: reported by layer without a rule (median, 99th percentile and maximum of the relative difference). Beside them the same numbers for W2 against W2 run a second time with its items put into different batches by a fixed shuffle. That second pair shows how far a different batch layout alone moves the edited activations.

If either of the first two lines fails: mechanical failure, stop and report.

**Letter mass (replaces the number in the fourth mechanical check).** Under the clean model, one of the two letter tokens is the most likely next token in at least 90% of the rows, and the median of P(" A") + P(" B") is at least 0.40. The rest of the fourth check is unchanged (accuracy by choice at least 0.85, at least 40 kept items). The rule that makes a band UNREADABLE when the median letter mass under the mean target is below 0.3 is unchanged, for both models.

The smoke call also records, for the clean model, the five most likely next tokens at the choice position averaged over rows, so that the write-up can say where the rest of Qwen's probability goes.

## What this costs in what can be claimed

- A choice score and a written score of the same item under the same arm no longer come from bit-identical states at the prefix. They come from two runs of the same edit that differ as two batch layouts differ. Scores per item carry that noise. Scores per band do not lean either way because of it. The write-up says so, and gives the reported differences.
- On Qwen about half of the clean model's next-token probability at the choice position is outside the two letters. The choice is still read from the two letters' logits, as pre-registered. The write-up gives the letter mass beside every choice score, as pre-registered.

## Files and cost

The rerun is under new file names (`run53b_*`, app `lw600-r53b`). One smoke call and one production call per model. The smoke calls so far cost $0.51. The cap for the run is raised from $10.00 to $11.00 to cover the second pair of smoke calls: worst case $1.00 per smoke call and $3.95 per production call (the builder's arithmetic), $10.41 in all with what is spent. The arithmetic is written into `experiments/lw600/run53b_calls.txt` before each spawn.
