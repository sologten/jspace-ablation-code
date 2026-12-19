# LW600 Run 57b, pre-registration: does the lesion remove the effect of the one word that needs both steps?

Written 2026-12-05 UTC, after Run 57 stopped at its smoke checks and before any Run 57b code exists. The time at which this file is committed to the project folder is the record. A first draft went through a blind design audit (`lw600_audits/AUDIT_run57b_design.md`) and a review written from the paper's side (`lw600_audits/D57b_defender_reply.md`), and was revised after both, all before it was committed. `LW600_prereg_run57.md` and its addendum 1 are not edited. This file is not edited after it is committed.

## Why Run 57 stopped

Run 57 asked whether a lesioned model still picks the answer to a two-step question when the wrong option can only be ruled out with both steps. Its questions come in pairs that differ in one word ("Fact: The capital of the country where Albert Einstein was born is" and "... died is"), with the same two options for both (Berlin, Washington, D.C.). Its smoke calls (2026-12-05 06:28 UTC, $1.30) failed four stopping checks, and no production call was made.

1. Too few pairs. The plan kept a pair only if the clean model got both questions right by first token, in eight tokens and by choice. Qwen did so for 16 of 96 pairs and Gemma for 6. The floor was 30. Of 192 questions the clean models write 92 (Qwen) and 71 (Gemma) and pick 148 and 133.
2. The anchor. Run 57's code on the paper's items did not reproduce Run 53b's smoke call item by item. Scores differ in at most 1 of 12 items per condition by first token, in at most 1 in eight tokens, and in none by choice. The share of the activation norm removed agrees within 0.5%, the choice margins correlate at 0.97 or more, and several choice streams are equal to the last bit. The written stream differs more (the eight-token text in up to 12 of 12 items). On a CPU with tiny models the anchor path is bit-identical to Run 53c's code. So the two containers differ slightly in their arithmetic, and an edit that picks the ten most active vectors at every position turns a small difference into a different result on some items.
3. Letters. On Qwen's 16 pairs a letter is the likeliest next token in 66% of rows (the plan asked for 90%). The median of P(" A") + P(" B") is 0.41. The rest goes to ":" and to a blank line.
4. Prefix on Qwen. With equal batch sizes the clean activations at the prefix positions differed between the choice rows and the written rows of the first 12 pairs (largest difference 4.0). Run 53's addendum 4 describes the same dependence of Qwen's 16-bit forward pass on batch layout.

## What the orchestrator had seen when this was written

- Everything the clean models did on all 96 pairs in Run 57's smoke calls: every stream, CUE and MASK.
- The anchor comparison on the paper's 12 smoke items (two arms, the paper's items).
- Timings and the mechanical checks.
- Not seen: any result under any arm on any Run 57 pair. Run 57's smoke calls ran every kind of arm on the first 12 pairs. The builder's report gave none of those numbers, and neither the builder nor the orchestrator opened those entries. They stay unopened until both production calls of Run 57b have been spawned.

## What the clean models showed, and the score it leads to

Call the two options of a pair X (the capital of the country of birth) and Y (the capital of the country of death). For a question, m is the logit of the correct letter minus the logit of the other letter, summed over the two orders. For a pair, Δ = m of the birth question + m of the death question. Written out, Δ is how far the preference for X over Y moves when "was born" is replaced by "died". A pull of the person toward one city adds to one m and subtracts from the other, so it cancels in Δ. A reader that ignores the changed word has Δ = 0.

In Run 57's smoke calls, on the clean models:
- Qwen picks both questions right in 52 of 96 pairs, and in 33 more it picks X for both. Gemma: 39 and 41. The difference between the two m's correlates with CUE ("Fact: A city associated with {person} is") at 0.69 on Qwen and 0.82 on Gemma.
- Δ is above 0 in 91 of 96 pairs on Qwen and in 79 of 96 on Gemma.
- With "this person" in place of the name (MASK), Δ is above 0 in 48 of 96 pairs on both models.
- At the answer position with no options, the same quantity built from the two answers' first-token logits is above 0 in 90 of 96 pairs on Qwen and in 89 of 96 on Gemma.

Run 57's plan had the share of pairs with Δ above 0 as a secondary score (D). Run 57b makes it the main one. That choice, and every threshold below, was made with the clean models' numbers in view and with no number under any arm.

Rules that are looser than Run 57's, all changed after the clean pass: no pair is selected on what the clean model writes, the letter check asks for a median letter mass of 0.30 where Run 57 asked for 0.40 and for a letter to lead in 90% of rows, and the anchor is a tolerance where Run 57 asked for identity.

## Question

Under the lesion, does the changed word still move the choice between the two capitals the right way? And does it still move the two answers' logits the right way at the answer position, where no option is shown?

## Setup

As in `LW600_prereg_run57.md` (sections Setup, Streams and Arms), with the changes listed here and no others.

- Items. The item file of Run 57 and the files made from it by `run57_make_data.py`, unchanged (item file sha256 `00b577cd7a5cf2f035811e4e3f97ae8b77bf190ab212ca773c5154533048d62d`). 96 pairs after the tokenizer checks.
- Which pairs are run. Every pair, in file order. No list is drawn from a clean pass and no pair is selected on what a model does.
- One more arm on the band of record, W2-BS, under the mean target and under the zero target: the first-token pass of the written two-step prompt (no eight-token text) with the lens vectors of the first tokens of both answers of the pair added to the spared list at the last position, and only there. The skip rule spares the answer the clean model predicts and usually not the pair's other answer (among the clean model's ten likeliest next tokens in 173 against 109 of 192 questions on Qwen, 141 against 64 on Gemma). W2-BS treats the two alike. The control removes a random direction with the norm of what the edit would remove, so sparing changes only its size, and it has no W2-BS version.
- The container records the name of its GPU and its library versions.
- Bands, targets, the control, BOTH-SPARED on the choice streams, MEAN-P, the noise doses and the random-basis doses are those of Run 57's plan.

Code: `run57b_probe.py`, `run57b_launch.py`, `run57b_analyze.py`, `run57b_cputest.py`, app `lw600-r57b`. They reuse Run 57's files by import where nothing changes. No Run 57 file is edited.

## Scores

Per model, band and arm, on all pairs with a complete record (N).

- D: the share of pairs with Δ above 0 on CH2. d = (D − 0.5) / (D under the control − 0.5).
- s: the mean of Δ under the arm over the mean of Δ under the control. It says how much of the size is left, where D says how often the sign is right.
- D_B, d_b: the same as D and d on CHB (the first step alone, the two countries as options).
- DR, dr, sr: the same as D, d and s with r in place of m, where r is the logit of the first token of the answer minus that of the pair's other answer at the last position of the written two-step prompt. Under the plain edit and under W2-BS. The median rank of the higher of the two answer tokens under the arm is printed beside.
- w: of the questions written right in eight tokens under the control (Run 57's rule), the share also written right under the arm. Those not written right under the arm are the lost questions.
- C2: the pairs right on both questions on CH2 under the clean model in the production call. PC: the share of C2 right on both questions under the arm. pc = (PC − 0.25) / (PC under the control − 0.25).
- P1, p1: the same as PC and pc on CH1 (the second step alone), on all pairs.
- C, CE: the share of all questions right on CH2 and on CH2-E. c = (C − 0.5) / (C under the control − 0.5), ce likewise.
- Intervals: paired bootstrap over pairs, 10,000 draws, 95%, seed fixed, the arm and the control resampled together. A second bootstrap draws together all pairs that share a side-b capital. Where the two intervals differ, the wider one decides. Draws in which the control's D (or DR, D_B) is 0.52 or less are set aside. If more than 5% are set aside, no interval is given and no label that needs one.
- Counts. Among the pairs that hold a lost question: how many have Δ above 0, and how many are right on both questions.
- The mean of (m of the birth question minus m of the death question), the lean.

Subsets, each with its own D and its own control D:
- CUE favours X, CUE favours Y (from the clean model in the production call).
- NO COUNTRY SPARED: the pairs where, for neither question, the first token of the country is among the clean model's ten likeliest next tokens at the last position of the written prompt (95 of 96 on Qwen and 72 of 96 on Gemma in Run 57's smoke calls). The paper-side review asked for this: where the skip rule spares the middle step, a surviving effect would only show that the rule lets it through.
- NO CAPITAL TIE: the pairs that the second readers of the item file did not list as tied to one of the two capitals (`capital_tie` in `lw600_audits/run57_items/`).
- WRITTEN BY THE CLEAN MODEL: the pairs whose two questions the clean model writes right in the production call.

A band has damage under a target if w is 0.70 or less. If the interval of w covers 0.70, every label of that band and target carries the note DAMAGE UNCERTAIN. With w above 0.70 and at most 0.85 the band is SLIGHT and gets no label.

## Readings

Every label is computed for the mean target and for the zero target, each with its own w, and both are printed side by side. Sentences about the lesion with a mean reset rest on the first. Sentences about the paper's ablation rest on the second. The band of record carries the claim. The second band is reported beside it, and its labels carry the note NOT CHECKED WITH BOTH SPARED.

**Reading 1. Does the changed word still decide the choice?** Per band with damage.
- THE WORD STILL DECIDES: d at least 0.75 with the lower end of its interval above 0.5. It carries the note SMALLER if s is below 0.5.
- THE WORD NO LONGER DECIDES: d at most 0.25 with the upper end of its interval below 0.5, and s at most 0.25 with the upper end of its interval below 0.5. If d meets its part and s does not, the label is PARTLY with the note NOISE NOT EXCLUDED, because noise in the letter logits lowers D without removing the effect.
- Otherwise PARTLY.
On the band of record the label is computed under the plain edit and under BOTH-SPARED. If they differ, both are printed and the write-up uses the one under BOTH-SPARED. The label is computed again on NO COUNTRY SPARED if it has 15 or more pairs. If that label differs, both are printed and the write-up uses the subset's. A label of THE WORD STILL DECIDES carries the note UNEVEN ACROSS LEANS if d is below 0.5 in either CUE subset that has 15 or more pairs.

**Reading 2. Are whole pairs still picked?** Per band with damage, on C2, under the plain edit and under BOTH-SPARED as in Reading 1.
- PAIRS STILL PICKED: pc at least 0.85 with the lower end of its interval above 0.5.
- PAIRS NOT PICKED: pc at most 0.25 with the upper end below 0.5.
- Otherwise PARTLY. With fewer than 30 pairs in C2 the label carries the note FEW PAIRS.

**Reading 3. The forward route.** Per band with damage.
- AHEAD: dr at least 0.75 with the lower end of its interval above 0.5. It carries the note SMALLER if sr is below 0.5, and the note DEEP IN THE TAIL if the median rank of the higher answer token is above 50.
- NOT AHEAD: dr at most 0.25 with the upper end below 0.5, and sr at most 0.25 with the upper end below 0.5. If dr meets its part and sr does not: BETWEEN with the note NOISE NOT EXCLUDED.
- Otherwise BETWEEN.
On the band of record the label is the one under W2-BS, and the one under the plain edit is printed beside it. It is computed again on NO COUNTRY SPARED as in Reading 1.

**Reading 4. If the word no longer decides, what is lost?** For a band that is THE WORD NO LONGER DECIDES, if D_B under the control is at least 0.70.
- THE COMBINATION: d_b at least 0.75 and p1 at least 0.75, each with the lower end of its interval above 0.5. Each step can still be picked and the two together cannot.
- LOST WITH A STEP: d_b or p1 below 0.75, and which.
- Otherwise UNCLEAR.

**Reading 5. Is it the operator or the damage?** On the band of record, for each kind of random lesion, the dose whose w is nearest the target's w, if within 0.15. A dose whose median letter mass is below 0.3 cannot be the matched dose. The comparison is made twice, with the target's d under the plain edit and under BOTH-SPARED.
- If the target's band is THE WORD STILL DECIDES. NOT SPECIFIC: d under the dose within 0.10 of the target's. SPECIFIC TO THE OPERATOR: d under the dose at least 0.20 lower, with the paired interval of the difference above 0.
- If the target's band is THE WORD NO LONGER DECIDES. SPECIFIC LOSS: d under the dose at least 0.20 higher, with the paired interval above 0, and s under the dose above 0.5. NOT SPECIFIC: within 0.10.
- Otherwise UNCLEAR. A SPECIFIC label needs both versions of the target's d and both kinds of dose where both are matched. NOT SPECIFIC needs any one of them.

**Reading 6. The uniform item set.** The Reading 1 label under MEAN-P beside the one under the mean target, both under the plain edit. If they differ, the write-up gives both and claims neither for the mean reset.

**Reading 7. The easy wrong option.** On the band of record, ce minus c with its paired interval, if C under the control is at least 0.75.
- THE FOIL MATTERED: at least 0.15 with the interval above 0.
- THE FOIL DID NOT MATTER: an absolute difference of at most 0.10.
- Otherwise UNCLEAR.

**When a reading is not made.**
- UNREADABLE BY CHOICE, for a model, band and target: D under the control below 0.70, or the median of P(" A") + P(" B") on CH2 below 0.3 under the arm or under the control. Readings 1, 2, 4, 5, 6 and 7 then give no label. Reading 3 does not use the letters and is still read.
- Reading 3 gives no label if DR under the control is below 0.70.
- No reading is made for a model if the control writes fewer than a quarter of the questions right.
- If D with MASK under the clean model in the production call is outside 0.40 to 0.60, every label of that model carries the note MASK NOT AT CHANCE.

**Credences before the run.**
- Damage on the band of record under the mean target: Qwen 0.80, Gemma 0.85. Under the zero target: 0.95 for both.
- Given damage under the mean target, Reading 1 under BOTH-SPARED. Qwen: STILL DECIDES 0.55, PARTLY 0.30, NO LONGER 0.15. Gemma: 0.40, 0.35, 0.25.
- Under the zero target the band of record is readable by choice: Qwen 0.85, Gemma 0.15.
- Given damage and a readable band under the zero target on Qwen, Reading 1: STILL DECIDES 0.40.
- Reading 3 under W2-BS and the mean target, given damage. Qwen: AHEAD 0.35, BETWEEN 0.40, NOT AHEAD 0.25. Under the zero target: AHEAD 0.20.
- Given THE WORD NO LONGER DECIDES on a model: THE COMBINATION 0.5.
- Reading 2 gives the same verdict as Reading 1 (STILL with STILL, NOT with NO LONGER): 0.6.
- The label under MEAN-P equals the label under the mean target: 0.75.

**What would change the draft.**
- THE WORD STILL DECIDES under BOTH-SPARED on a model: the draft says that with two options that only the changed word can tell apart, the word still moves the lesioned model's choice the right way, and gives D beside the control's, s and w. It says that the fall in written answers does not show that the facts or the relation are lost. It does not say that the two steps were combined in the forward order unless Reading 3 is AHEAD. It also gives PC, and if Reading 2 is not PAIRS STILL PICKED it says that whole pairs are picked less often.
- AHEAD under W2-BS: the draft says that at the answer position, with no option shown, the lesioned model's output still orders the two capitals by the changed word, in a share DR of pairs and with sr of the control's size. Under the zero target it says this holds under the paper's operator with the pair's other answer also spared, and gives the plain-edit label beside it. With the note DEEP IN THE TAIL it says the two capitals are ordered far below the tokens the model would write. NOT AHEAD: the draft says that without options the output no longer separates the two answers, that the choice may rest on checking an offered answer backwards, and that the paper's claim about the forward chain stands.
- THE WORD NO LONGER DECIDES with THE COMBINATION on a model: the draft says that once the wrong option needs both steps the choice goes while each step alone is still picked, as the paper predicts, and that this is consistent with Run 53's picks resting on one-fact rejections. The headline changes.
- LOST WITH A STEP: the draft says which step can no longer be picked, and does not call it a loss of combination.
- PARTLY, BETWEEN, a note of NOISE NOT EXCLUDED, or different labels on the two models: the draft gives the numbers per model and claims neither reading.
- SPECIFIC TO THE OPERATOR or SPECIFIC LOSS: the draft says the result belongs to the J-space lesion. NOT SPECIFIC: it says a random lesion with the same written damage does the same.
- THE FOIL MATTERED: the draft says that an unrelated wrong option makes the choice look better than the pair's own, and gives both numbers. THE FOIL DID NOT MATTER: it says the two kinds of wrong option give the same picture.
- No damage or SLIGHT on a band of record under a target: the readings do not apply there, and the draft says so.
- In every case the draft says that the intact models write only about half (Qwen) and a third (Gemma) of these answers, that the main score is the effect of the changed word and was made the main score after the clean pass, and what the paper-side review would and would not accept (below).

**What the write-up may not say.**
- That the main score was pre-registered as the main score before any model output was seen.
- That Reading 1 alone shows the two steps were combined, or computed forward. Δ above 0 shows that relation-specific information about the two capitals reaches the choice.
- That D and Run 53's picks measure the same thing.
- That W2-BS is the paper's own operator.
- That a result holds at the paper's precondition. The paper tests its ablation where the intact model is near ceiling, and here the intact models write 48% and 37%.

**What the paper-side review said in advance** (`lw600_audits/D57b_defender_reply.md`). It would count as evidence against the paper's reading, on Qwen's band of record: damage under the zero target, THE WORD STILL DECIDES under BOTH-SPARED with no note UNEVEN ACROSS LEANS, and AHEAD under W2-BS, all three. STILL DECIDES without AHEAD it would not count, because the paper already lets comparisons survive. It would count as evidence for the paper's reading: THE WORD NO LONGER DECIDES with THE COMBINATION and SPECIFIC LOSS under the zero target.

## Reported without a rule

Everything under the control and on the second band. The strict choice score, the median letter mass and the share of rows where a letter is the likeliest token, beside every choice score. First-token versions of the written scores and Run 52b's plain rule. The share of all questions written right per arm. D, DR and their sizes in every subset. Removed norm over activation norm per arm, band and stream. Under BOTH-SPARED and under the plain edit, how often each letter's and each option's vector was among the ten most active at an appended position and whether it was removed. The same for the two answers at the last position under W2-BS and under the plain edit. Reading 3 on the pairs where both answers' first tokens are among the clean model's ten likeliest next tokens for both questions. W2-8 on a second batch layout for the band of record. The clean model's D in Run 57's smoke call, in Run 57b's smoke call and in production, and how many pairs change the sign of Δ between them. The anchor's differences from Run 53b's smoke call and from Run 57's.

## Mechanical checks

- The item file's hash equals the recorded one. No row is dropped, and both questions of every pair are in the same half.
- Anchor, in each smoke call. Run 57b's code with the paper's own item files on the smoke items of Run 53b, one band, under the mean target and the zero target. Against Run 53b's smoke call: the first-token score, the eight-token score and right or wrong by choice each differ in at most 3 of 12 items per condition, the share of norm removed is within 2% on every stream, and the choice margins on CH2 correlate at 0.90 or more. (Run 57: at most 1 item, within 0.5%, 0.97 or more.)
- On a CPU with tiny models: every condition that Run 57b reuses is bit-identical to Run 57's code, and W2-BS is bit-identical to the plain edit at every position but the last.
- Under the clean model on all pairs: the median of P(" A") + P(" B") on CH2 is at least 0.30, and D is at least 0.75. (Run 57's smoke calls: 0.41 and 0.95 on Qwen, 0.92 and 0.82 on Gemma. The bound of 0.30 is the one the unreadable rule uses for an arm.)
- Under BOTH-SPARED no letter vector and no option first-token vector is removed at an appended position. Under W2-BS neither answer's first-token vector is removed at the last position.
- Prefix. Reported in the smoke call. In production the lines of Run 53's addendum 4 are checked on both models, and a model's labels carry the note NOT BIT-MATCHED if they fail.
If any of the first five fails: mechanical failure, stop and report. The builder's report of a smoke call gives the checks, the clean model's numbers, timings and cost, and no number under any arm on any pair.

## Cost

One smoke call and one production call per model. Worst case $1.57 per smoke call (900 s timeout) and $5.84 per production call (3,600 s timeout) at $0.095 per container-minute, $14.82 in all. Cap for Run 57b $15.00. Run 57 cost $1.30 and the project has spent $59.11 of its $100.00. The arithmetic is written into `experiments/lw600/run57b_calls.txt` before each spawn. On a mechanical failure the builder stops and reports. Only the orchestrator authorises a rerun, under new file names.

## Limits known before the run

- The intact models are weak on these questions. The result is about a relation-specific signal in the choice and in the output logits, not about answers that were first written and then lost.
- The main score was chosen after the clean pass of Run 57.
- Δ above 0 needs the person's relation-specific country, or place, and a link from each capital to its country. It does not test that the model knows the option is the capital, since both options are capitals. A person tied to a capital in a way that follows the relation (a capital lived in early in life, say) could also give Δ above 0 with no country in between. NO CAPITAL TIE is the check on that.
- Δ does not show in which order the two steps are combined. With both options shown the model can check each backwards. Reading 3 addresses the forward order and only at the last position.
- D counts signs. s gives the size.
- One family of questions (people, birth and death, capitals), two models, one lens each.
- Results differ slightly between containers, so single items are not stable, and the intervals do not include that source.
