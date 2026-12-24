# LW600 Run 79 pre-registration: does the paper's zero reset also spare the questions whose facts are in the prompt?

Written 2026-12-24, 12:01 UTC, before any Run 79 code exists. The file-system time of this file is the record. This file is not edited after that. Changes go into addenda.

## Why this run

The post (draft v66) says that ablated Qwen loses one-step facts from memory (70 to 48 right of 72) but still answers three-step questions about a story in the prompt (58 to 55 of 60), and still does sums like (a + b) x c + d (40 to 38 of 40). All of these use the mean reset. The paper's own ablation sets the same coordinates to zero, which is harsher. With it, one-step facts drop to 16 of 72. The post has to say that the stories were never run with the paper's version. This run does that, for the stories and for the sums.

## What had been seen when this was written

- Every result of Runs 21 and 16 (mean reset, no zero arm), and the rerun of both on the J++ lens (Run 59).
- The zero reset elsewhere on Qwen. One-step facts 16 of 72 (Run 53c). Names written 41 of 153. The capitals of the birth and death countries, with both countries stated in the prompt, 56 and 60 of 96 pairs, against 85 and 87 with the mean reset (Run 61). Forty simpler sums such as (6 * 7) + 5, all right.
- Not seen, because it does not exist: any score of the 60 stories or of the 40 sums under a zero reset.

## Setup

Qwen3.6-27B and the J-lens of Runs 21 and 16. Layers 29 to 59. At every real position of every one of these layers, and at every decoding step, the ten most active J-vectors are chosen, skipping the intact model's ten likeliest next tokens at that position.

Two question sets.

1. Stories. The 60 two-chain stories of Run 21, each asked at one, two and three steps (180 questions). Run 21's code, prompts, batches and both of its readers. Means from the 300 texts in chat format.
2. Sums. The 40 "(a + b) x c + d" problems of Run 16, after two worked examples. Run 16's code, prompts and written answer. Means from the same 300 texts as plain text, as in Run 16.

Four arms on each set, all in one job.

- Intact.
- Mean reset. Run 21's arm `jin|29-59|k10|chat` and Run 16's arm `jin|29-59`, unchanged. This is the check that the setup matches.
- Zero reset, h <- h - P h, where P projects on the span of the same ten vectors. `make_edit53` with op `raw_zero` from `run53_probe.py`, unchanged, as in Runs 53 and 61.
- Random. The same function with op `rand_raw`. At each position and layer a random direction with the length the zero edit would have there. One seed.

A known property of the random arm. It does not remove the J-part, so the length it copies stays large from layer to layer, while the zero arm has less left to remove. In Run 61 it changed the activations by 0.13 of their length against 0.056 for the zero reset. So it is the larger edit of the two. Both sizes are reported.

Run 21's function and Run 16's function run as they are. The changes are the two new arms, the output folder, and for Run 16 the restriction to the 40 sums and to the written answer.

## Scoring

As Runs 21 and 16 scored.

- Story. Right when the first content word of the written answer is the answer, with no "not" before it (`run21_chain.score_free`, field `lenient`). Counts out of 60 at each depth.
- Sum. Right when the first number on the first line of the written answer is the answer (`run16_mhanomia.score_answer`, field `lenient`). Count out of 40.

## The setup check, read before any zero-reset number

1. Stories. Intact within 2 of 60, 60 and 58 at one, two and three steps. Mean reset within 2 of 59, 58 and 55.
2. Sums. Intact at least 39 of 40. Mean reset within 2 of 38. Run 16 ran the sums in batches with other tasks, so single items can differ.
3. In the job's own container, on real activations at layers 29, 44 and 59, the zero edit equals the mean-reset code with the mean set to zero, and equals the library's version of the paper's ablation (`interv.jspace_topk_ablate`), and the random edit has the zero edit's length. Median relative difference under 1% for each.

The analysis script prints this check first and stops if it fails. Then the cause is found and written into an addendum before the zero-reset numbers are read.

## Readings

**Stories.** Z3 is the number of three-step questions right under the zero reset, of 60. The cut-offs are 85% and 40% of the intact score, given here for an intact score of 58.

- HOLDS. Z3 at least 50.
- FALLS PARTLY. Z3 from 24 to 49.
- COLLAPSES. Z3 at most 23. Under this reset one-step recall keeps 16 of the 70 facts that the intact model gets (23%, interval 15% to 34%), and a story score this low could not be told apart from that.

**Sums.** HOLDS at 34 of 40 or more, FALLS PARTLY from 17 to 33, COLLAPSES at 16 or fewer.

Two further readings, only if the stories do not hold. Intervals are 95%, from 10,000 draws of stories.

*Does the loss grow with the number of steps?* The loss at a depth is intact minus zero reset. EXTRA is the loss at three steps minus the loss at one step.
- MORE STEPS, MORE LOSS. EXTRA at least 6 stories with its interval above 0. This favours the paper's reading.
- THE SAME AT EVERY DEPTH. EXTRA under 6 with an interval that covers 0. The zero reset then breaks reading a stated fact or writing it down, whatever the number of steps.
- Otherwise UNCLEAR.

*Is it the J-directions?* SPECIFIC if the random arm gets at least 6 more three-step questions right than the zero reset, with the paired interval above 0. Otherwise NOT SPECIFIC.

## What each outcome would mean for the post

- Stories HOLD and sums HOLD. The main claim is also true of the paper's own version of the ablation, and gets stronger. The sentence that the story questions were not run with it goes.
- Stories HOLD, sums do not. The claim about stated facts extends to the paper's version, the claim about the sums does not, and the post has to say so.
- Stories FALL PARTLY. The claim stands as written for the mean reset only, and the zero-reset count has to stand beside it. The post may add that stories lose less than recall under the paper's version only if the interval of the share kept lies above 34%.
- Stories COLLAPSE. The main claim is not true of the paper's ablation. The title and the first paragraph would have to be limited to the mean reset.

## Forecast

Stories. HOLDS 0.50, FALLS PARTLY 0.42, COLLAPSES 0.08. Sums. HOLDS 0.55, FALLS PARTLY 0.33, COLLAPSES 0.12.

## Reported without a rule

- Run 21's A/B picks (right in both orders) at each depth under every arm.
- How many wrong story answers name the other chain's answer, and what the other wrong answers are.
- Run 16's pick between the right answer and the arm's own wrong one.
- The size of each edit relative to the activation.
- Agreement with the saved answers of Runs 21 and 16, question by question.

## Budget

One call for both sets. Expected 6 to 7 container minutes at $0.095 a minute, about $0.65. Worst case of a call, its 12-minute limit plus 90 seconds, $1.28. The cap for Run 79 is $2.00. A second call is made only if the first fails and the total would stay under the cap. Past that the user is asked first.
