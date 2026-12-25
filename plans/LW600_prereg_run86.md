# LW600 Run 86 pre-registration: word problems answered without written steps, and the stories on Gemma

Written 2026-12-25, 17:40 UTC, before any Run 86 code exists. The file-system time of this file is the record. This file is not edited after that. Changes go into addenda.

## Why this run

The post (draft v73) lists two gaps among its reasons it could be wrong.

1. In the paper, math word problems answered without written steps get worse under the ablation, even though their facts are in the prompt. The post has not tested those.
2. Gemma-3-27B loses about half of even easy sums, and the stories were never run on it.

This run fills both.

## What had been seen when this was written

- Every result of Runs 16, 21 and 79 on Qwen. Stories at three steps, 58 intact, 55 mean reset, 57 zero reset, 59 random, of 60. Sums like (a + b) x c + d, 40, 38, 38 and 38 of 40.
- Gemma on 40 easy sums like (6 * 7) + 5. All 40 intact, 21 with the mean reset, 0 with the zero reset, 39 with a random control. That older run (`paper_A/jabl/run_arith_fixed.py`) did not use the post's ablation. It spared only the one likeliest next token, where the post spares ten, and it took its means from the sums themselves, where the post takes them from other text.
- Gemma's one-step facts from memory, first token, 87% intact, 12% mean reset, 1% zero reset, 75% random (Run 53c).
- The paper's text on GSM8K. Problems solved with written steps lose much less than the same problems answered directly. Our copy of the paper gives no scores, prompt or number of problems.
- Of GSM8K itself, only counts. 1,319 test problems, all with whole-number answers, most with two to four steps. Both models' tokenizers split every number into single digits, so no J-vector stands for a number like 18.
- Not seen, because it does not exist: any answer of either model to a GSM8K problem or to the new problems, and any answer of Gemma to the stories or to the (a + b) x c + d sums, under any condition.

## Question sets

1. **GSM8K, direct.** 300 of the 1,319 test problems, drawn with seed 86, the same for both models. The problem, then "Answer with one number only. Do not write any steps." Chat format, thinking off. Read from the copy on the project owner's own Modal volume. The problem texts stay in the container. Results keep the problem's index, its right answer, its number of steps and the model's answers.
2. **Own problems.** 60 short problems written by a script, each with a starting number and three changes ("Ben has 4 more pens than Ana"), asked at one, two and three steps about the same text (180 questions). Same instruction. Every number and every result is a single digit, so each result does have its own J-vectors, and no right answer appears in the prompt. They cannot have been memorized, and their number of steps is known.
3. **Stories, Gemma only.** The 60 stories of Run 21 at one, two and three steps, with its prompts and scorer, written and picked (both option orders).
4. **Harder sums, Gemma only.** The 40 "(a + b) x c + d" sums of Run 16 with their prompts.
5. **Easy sums, both models.** The 40 sums of `run_arith_fixed.py` with their prompts, now with the post's ablation.

## Arms

As in Run 79. Ten most active J-vectors at every real position of every band layer and at every decoding step, skipping the intact model's ten likeliest next tokens there. Layers 29 to 59 on Qwen, 24 to 57 on Gemma.

- Intact.
- Mean reset, "ablated" in the post. Means of 300 other texts, in chat format for chat prompts and as plain text for the sums.
- Zero reset, the paper's.
- Random. At each position and layer a random direction with the length the zero edit would have there. One seed. In Run 79 this ended up as the largest of the three edits.
- Gemma's stories and sums also get a fifth arm, the zero reset with the very first token left alone. Gemma's first token has extreme activations that many attention heads rely on, so zeroing there could break the model for a reason that has nothing to do with the J-space. This arm has no rule.

## Scoring

- Number questions. Right when the first number in the written answer equals the right answer. Commas and a dollar sign are ignored. Up to 12 new tokens. A second score, the last number written, is reported beside it.
- An answer counts as "with steps" when an arithmetic sign follows its first number or when it holds two or more numbers.
- Stories. Run 21's scorer, first content word. Picks are right only when right in both orders.

## Checks, read before any other ablated number

1. **Same results as before on Qwen.** The new script asks Qwen the 60 three-step stories and the 40 harder sums again. Intact within 2 of 58 and 40, mean reset within 2 of 55 and 38, zero reset within 2 of 57 and 38.
2. **The edits, on both models.** On real activations at three layers, the zero edit equals the library's version of the paper's ablation, the mean edit equals the code of the earlier runs, and the random edit has the zero edit's length. Median relative difference under 1% for each.
3. **The intact model can do the task.** At least 90 of 300 on GSM8K. At least 36 of 60 at each depth on the own problems and the stories. At least 34 of 40 on the sums. A set that fails this is reported but not read for that model.
4. **The answers are direct.** At most 5% of the intact model's GSM8K answers are "with steps".

The analysis prints these first. If check 1 or 2 fails it stops, the cause is found and written into an addendum, and only then are the other numbers read.

## Readings

SHARE is the number right under an arm divided by the number right intact, on the same questions. Intervals are 95%, from 10,000 draws of problems (of stories for sets asked at three depths).

**Level**, for the mean reset and for the zero reset, with Run 79's cut-offs.
- HOLDS. SHARE at least 0.85.
- FALLS PARTLY. SHARE from 0.40 up to 0.85.
- COLLAPSES. SHARE under 0.40.

For sets asked at three depths the level is read at three steps.

**Specific to the J-directions?** SPECIFIC when the random arm gets more right than the arm by at least 10% of the intact score, with the paired interval above 0. Otherwise NOT SPECIFIC. The random edit is larger than the mean reset, so this is a strict test for the mean reset.

**Does the loss grow with the number of steps?** Own problems and stories only, and only if the level is not HOLDS. EXTRA is the loss at three steps minus the loss at one step.
- MORE STEPS, MORE LOSS. EXTRA at least 6 of 60 with its interval above 0.
- THE SAME AT EVERY DEPTH. EXTRA under 6 with an interval that covers 0.
- Otherwise UNCLEAR.

GSM8K is the main word-problem test. The own problems are there to explain it. If the two disagree, GSM8K decides what the post says about "word problems", and the own problems are reported beside it.

## What each outcome would mean for the post

**Word problems on Qwen (mean reset).**
- HOLDS. The bullet "I haven't tested those" becomes a result in the post's favour, and Section 4 can say that the claim about facts in the prompt covers word problems too.
- FALLS PARTLY or COLLAPSES, and SPECIFIC. The paper's result shows up on Qwen as well. The claim that multi-step questions survive when the facts are in the prompt has to be limited to look-ups and short sums. The word-problem count goes into the reasons the author could be wrong, into Section 4 and into Section 5, and the opening has to mention it.
- FALLS PARTLY or COLLAPSES, and NOT SPECIFIC. Word problems break under any edit of this size. The post reports the counts and draws nothing about the J-space from them.
- With a fall on GSM8K, the own problems say which story fits. If one-step problems fall as much as three-step ones, the loss is not about the number of steps. If three-step ones fall more, that favours the paper.

If the zero reset and the mean reset get different levels, the post gives both.

**Stories on Gemma (mean reset).**
- HOLDS. The main claim is true of a second model. The bullet on Gemma changes, and "only on Qwen" goes from Section 4.
- FALLS PARTLY or COLLAPSES. The main claim is about Qwen only, and the bullet and Section 4 give Gemma's counts. If the loss is the same at one step, it is not about multi-step reasoning. If it grows with steps, that favours the paper on Gemma.

**Easy sums on Gemma.** The new count replaces "about half" in the post whatever it is, because it uses the ablation that the post defines.

## Forecast

| | HOLDS | FALLS PARTLY | COLLAPSES |
|---|---:|---:|---:|
| Qwen, GSM8K, mean reset | 0.30 | 0.60 | 0.10 |
| Qwen, GSM8K, zero reset | 0.25 | 0.50 | 0.25 |
| Qwen, own problems, mean reset | 0.65 | 0.30 | 0.05 |
| Gemma, GSM8K, mean reset | 0.10 | 0.45 | 0.45 |
| Gemma, stories, mean reset | 0.35 | 0.45 | 0.20 |
| Gemma, stories, zero reset | 0.10 | 0.25 | 0.65 |

## Reported without a rule

- GSM8K by number of steps (one or two, three, four or more).
- Wrong answers that equal an earlier result in the same problem, which is what stopping a step short would give.
- How many answers are "with steps" in each arm.
- Gemma's picks on the stories, how many wrong story answers name the other chain's answer, and the fifth arm.
- The size of each edit relative to the activation.

## Not in this run

The paper's other half, the same problems with written steps. Long written answers under the ablation cost several times more, and the post makes no claim about them.

## Budget

Three calls that run at the same time. Qwen (check, GSM8K, own problems, easy sums), Gemma A (stories, both kinds of sums), Gemma B (GSM8K, own problems). Expected 21 to 23 container minutes in all at $0.095 a minute, about $2.10. Each call has a 12-minute limit plus 90 seconds to start, so the worst case is $3.85. The cap for Run 86 is $4.00. A call is repeated only if it failed and the total would stay under the cap. Past that the owner is asked first.
