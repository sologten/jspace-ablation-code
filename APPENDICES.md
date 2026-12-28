# Appendices

These belong to the post linked in the [README](README.md), which also lists where each run's code and results are. Section numbers refer to the [long version of the post](LONG_VERSION.md), and Figure 1 is [this figure](figures/lw600_fig1_v68.png). The “mean reset” is the ablation that the post calls “ablated”.

<a name="appendix-a"></a>

## Appendix A. What I reset (Section 1)

I use the paper’s widest (“heavy”) band on Qwen’s layers 28–59 or 29–59 out of 64 (by run, Appendix B), and Gemma’s 24–57 out of 62.

At each position in each edited layer, I project the activation onto the span of the ten selected directions. I replace that component with zero or with the corresponding component of a reference mean. The rest stays put. A skipped token’s score can still change because the directions overlap. Where a written answer starts, the ten skipped tokens include that answer whenever intact Qwen would give it, both from memory and with the facts in the prompt. For the sums it is also among the ten at about half of all positions, against 13–17% for the recall questions I checked (Run 16).

I estimated means separately for first, interior and last positions. I used 300 texts in chat format for naming. For factual completions I split prompts into two groups and used the other group’s means.

| Raw scores, heavy band | Intact | Zero reset | Mean reset | Random control |
|---|---:|---:|---:|---:|
| Gemma, sentiment label† | 100% | 0% | 84% | 96% |
| Qwen, one-step fact, written | 97% | 22% | 67% | 93% |
| Gemma, one-step fact, written | 87% | 1% | 12% | 75% |

*† This earlier run spared just one likely next token.*

The table scores the first token. The one-step control uses a random direction with the length of the zero-reset edit at that position (Run 53c, 72 Qwen and 69 Gemma prompts). For sentiment I kept the 56 of 60 reviews Gemma got right intact. The control averages three runs resetting random lens directions to their means.

[Peter Flo](https://pflo.org/jspace-4b.html) also found that J-space ablations disrupted ordinary next-token prediction on Qwen3-4B. These examples show that it could be helpful to try mean-reset ablations, in future works that test what the ablation selectively breaks.

<a name="appendix-b"></a>

## Appendix B. Reading Figure 1 and the medians (Section 2)

I divide each task’s score by its intact score and weight tasks equally. Some tasks use overlapping questions or select for high intact performance.

For one- and two-step facts in Figure 1, Qwen got 48 of 72 one-step completions right after the mean reset (70 intact, 67 with the random control) and 68 of 69 picks (69 intact). On two-step questions it got 51 of 107 completions right (105 intact, 99 with the random control) and 73 of 78 picks (74 intact). Section 3 uses the 75 that passed both tests, with the pick scored by adding the lead across orders (Appendix C). I scored the first token for one-step completions and allowed eight tokens for two-step completions. Picks required both option orders.

| Figure 1, Qwen | Layers | Source |
|---|---|---|
| Daggered tasks | 29–59 | Earlier ablation battery |
| Names, including verification and writing a listed name | 29–59 for mean, 28–59 for zero | Runs 44 and 49 |
| One- and two-step facts and the middle entity | 28–59 | Runs 52c and 53c/d |
| Property judgments and first letters | 28–59 | Run 55 |
| Three-step chain | 29–59 | Run 21, and Run 79 for zero |
| Short text | 28–59 | Run 49 |

Gemma’s inset uses layers 24–57 (Run 53c/d). The intervals treat each intact score as fixed.

The table below is the median percent of the intact score kept under the mean-reset ablation.

| How Qwen answers                    | Tasks |      J-lens | J-lens, common tasks | J++, common tasks |
| ----------------------------------- | ----: | ----------: | -------------------: | ----------------: |
| Letter or number of a listed option |    12 |         99% |                  99% |               89% |
| Yes or no                           |     7 |         87% |                  85% |               73% |
| A word on the page                  |     9 |         95% |                  95% |               55% |
| A word not on the page              |     8 |         49% |                  50% |               24% |
| A number not on the page            |     2 | 95% and 97% |          95% and 97% |       93% and 73% |
| Free text                           |     5 |         55% |                  64% |               39% |

*The last two columns cover 39 tasks with usable scores for both lenses. For the two number tasks I give both scores, arithmetic first.*

I also tried [Ayonrinde and Lindsey’s J++ lens](https://www.lesswrong.com/posts/nc9dHfcB22JdMzGbr/j-lens-jacobian-filtering-enables-more-faithful-workspace), which filters noisy gradients when estimating the directions. On the tasks both lenses share, J++ loses more in every format, including a word on the page (55% kept, against 95% with the J-lens).

For the J++ comparison (Runs 58, 58b and 59), I excluded three picture tasks because the processor check failed and intact scores differed, and one free-text task because it lacked J++ ratings. Item counts and scoring still vary on some tasks. I rescored four factual choice tasks by comparing A with B within each order. The saved J++ summary compared each letter across orders.

<a name="appendix-c"></a>

## Appendix C. Written answers, picks and controls (Sections 3 and 4)

*The next two paragraphs were written by Claude.*

**What I wrote down in advance.** For the two-step tests (Runs 52c and 53), the naming battery (Run 49), the 77-entity swaps (Runs 43, 45 and 47), the harder pairs (Run 57b), the zero reset on the stories and the arithmetic (Run 79), and the word problems and Gemma’s stories (Run 86), I wrote the scores and thresholds to a file before any code. Run 53’s file names the two readings of Section 3, and it lists the both-orders pick beside its main score, which adds the lead across orders. Two of its stopping checks were replaced after a test call. The grouping by answer format, the logit-lens comparison (Run 20), the 68 prompt pairs (Run 62i), the stated countries (Run 61), the story chains (Runs 21, 62c and 62d), the J++ rerun (Run 59) and the first letters of Gemma’s mistakes and the lean in its picks (Run 86) were not planned in advance.

**Two steps against two recalls (Run 52c).** I also asked each step of the two-step questions alone, and kept the 67 questions where intact Qwen gets everything right. Relative to the random control, mean-reset Qwen keeps 40% on the first step, 74% on the second and 53% on the full question, where two independent recalls would keep 30%. Under the zero reset it keeps 6%, against 3%. Gemma also shows no extra loss, under either reset. Two results fit the paper better. Mean-reset Qwen misses 9 of the 19 questions where it gets both steps right alone. And zeroing only Qwen’s layers 24–47 costs the full question 13 or 23 points more than two recalls would, depending on the scoring. The comparison is also too lenient if the same questions are fragile on both steps.

**Names (Run 49).** I used 153 of 167 descriptions that passed an earlier intact test of naming, recognition and property choice. I scored the first word. The random control was calibrated to the average size of the mean reset.

**Two steps (Runs 53c/d).** I scored an accepted answer anywhere in the first eight tokens. For the initial choice test I added the correct letter’s logit lead across orders to cancel a bias toward one letter. Of the 75 that passed both tests, 73 also passed each order separately. On the 54 with an alternative distractor like Krakow, intact and mean-reset Qwen each picked 52 correctly. The example in Section 3 uses this mean reset.

For two-step questions and harder pairs the control used the zero-reset edit length. Of four heavier noise levels on the two-step questions, the one closest in written score changed the activations about 7.4 times as much as the mean reset. On the Appendix B sets, that noise level wrote 40 of 107 answers and picked 71 of 78 with the lead added across orders, against 51 and 75 for the mean reset. Intact Qwen picked 76 on that score. That score is looser than the both-orders rule, which gives the 73 and 74 in Appendix B.

**Is this gap unique to the J-lens?** I tried selecting directions with the ordinary [logit lens](https://www.lesswrong.com/posts/AcKRB8wDpdaN6v6ru/interpreting-gpt-the-logit-lens), which reads each layer as if it were the last. For the logit lens I started both resets one layer later at layer 29, and matched ablation strength by how often they changed the next-token prediction on ordinary text. The gap was smaller with the logit lens. For both ablations, Qwen picked all 153 names correctly, but wrote **128 with the logit lens and 76 with the J-lens**. The Section 3 table starts at layer 28, so it has 74 written and 152 picked.

**Logit lens (Run 20).** I applied Qwen’s final normalization and output weights directly at each layer. Resetting 18 logit-lens directions changed the top prediction at 18.5% of positions on the 300 texts, against 18.7% for ten J-vectors. Both spared the ten likeliest next tokens. The edits differed in length.

**Harder pairs (Runs 57b and 61).** One question asks for the capital of the country where a person “was born,” and another question for “died.” Both questions get the same two capitals as options. A pair counts as correct only when the right letter is chosen under both orderings for both questions (4 picks). Take the Sergei Rachmaninoff example. The intact Qwen model picks Moscow for “was born” and Washington, D.C. for “died.” Ablated Qwen picks Moscow for both questions, even though Moscow’s share of the two choices’ probability drops from 85% in the “born” question to 61% in the “died” question.

For all 96 people, changing “was born” to “died” in the question shifts ablated Qwen’s preference in the right direction 84 times. Often it just doesn’t shift far enough for the pick to change.

All 96 people count. For writing, each eight-token completion had to include the correct present-day capital before any mention of its alternative. For picking, the planned score added margins across orders for each question. This gave 18 pairs for mean-reset Qwen against 45 for the control, and 39 against 31 on Gemma. Requiring all four picks, a later check, gave 6 against 25 and 12 against 16 respectively.

With both countries stated, the random control got 93 and 94 pairs right by sentence order. Under the zero reset, the pairs go from 0 right to 56 and 60. Most of the pairs it misses come from a lean towards answering A. Adding the lead across the two option orders gives 92 and 84 right, against 96 and 96 under the mean reset. Even intact Qwen assigned A and B together only about 10% probability on average, so it might well have generated something else.

*The rest of this appendix was written by Claude.*

**Story chains and arithmetic (Runs 21, 16 and 79).** Each of the 60 stories has two chains of three facts and is asked at one, two and three steps, with the mean reset on layers 29–59. A written answer is right when its first content word is the answer. Mean-reset Qwen wrote 59, 58 and 55 of 60 (intact 60, 60 and 58, random control 60, 59 and 58, using a random reset about 1.8 times as large). The arithmetic set is 40 problems after two worked examples, with 38 right under the mean reset, 40 intact and 40 with a random push of the same size. A random reset about three times as large got 0. Under the zero reset, on the same layers, Qwen wrote 60, 59 and 57 of the story answers and got 38 of the 40 problems. A random edit with the zero reset’s length at each position got 60, 60 and 59, and 38 (Run 79). The 40 simpler sums in Section 4 need the whole number to be right (layers 24–57 on Gemma, Run 86). Gemma gets 40 intact, 4 under the mean reset, none under the zero reset and 22 with the random control. With averages taken from the sums themselves instead of other text, it gets 16 under the mean reset. On J++ the three-step chain keeps 86% and arithmetic 93% (Run 59).

**Does the ablation reach the step before the answer? (`dd26survival`)** I tested this on 142 new three-step stories, made like the 60 above and each written in four versions (the second links swapped, the last links swapped, both or neither). Forty-eight stories were for choosing where to read the J-lens, and the counts here are from the other 94. The ablation is the mean reset on layers 29–59, with averages from 300 ordinary chat texts. I scored the first token, and every answer is one token.

- **How often the ablation hits the word.** I checked three tokens per prompt: the last token of the thing asked about, the question mark and the last token of the prompt. In 376 prompts, the word for the step before the answer (“bathroom”) was never among the ten reset J-vectors before layer 55. At layer 59 it was among them in 57 prompts. I didn’t check the story’s own tokens.
- **What is left.** At the question mark after layer 59, I compared the J-lens scores of the two words that could fill this step in a story. The right one scored higher in 328 of 376 prompts after the ablation and in 325 intact (guessing would get 188).
- **The extra reset.** On top of the ablation, I set the J-vectors of all 43 such words (149 spellings) halfway between their values in two versions of the story that swap the two words. I did this on layers 29–59, from the thing asked about to the end of the prompt. It removed about 82% of the difference between the two words. Two versions of each of the 94 stories make 188 questions. Qwen got 186 right intact, 178 with the ablation, 179 with the extra reset, and 178 with an equally large extra edit on 149 unrelated J-vectors. Resetting only the story’s own two words also gave 179.

This leaves some routes open. The extra reset didn’t touch the first step (“cabinet”), the story’s own tokens or other J-vectors that could stand for the same word, such as its Chinese translation.

**How big the random control is.** At each token and layer, the random vector is as long as the change the zero reset would make to the control run’s own activations. The zero reset clears most of the J-space in its first few layers, so its later layers have less to remove. Nothing clears it in the control run, so there the changes stay larger. Averaged over a run on Qwen, they are 2.6 times the zero reset’s on one- and two-step recall, 2.2 times on the stories and 2.0 times on the sums. I didn’t record the sizes for the math word problems.

**Word problems and one-digit sums on Qwen (Run 86).** The word problems are 300 of GSM8K’s 1,319 test problems, drawn at random, with the instruction “Answer with one number only. Do not write any steps.” The paper doesn’t give its prompt or number of problems, and Qwen may have seen some of these in training. On the 204 with three or more steps, Qwen gets 56 intact, 61 under the mean reset, 50 under the zero reset and 58 with the random control. I also made 60 word problems of my own, but intact Qwen gets only 10 of them at three steps, too few to read (4 under the mean reset, 2 under the zero reset, 15 with the random control).

Qwen splits numbers into digits, so a number like 42 has no J-vector of its own, and all 40 sums like (a + b) × c + d have a two-digit result on the way. So I also tried 60 sums whose every step is one digit. Qwen gets all 60 intact and under the mean reset, and 59 under the zero reset and with the random control.

**Gemma’s stories (Run 86).** Right answers of 60 at one, two and three steps:

| Gemma | Intact | Mean reset | Zero reset | Random control |
|---|---:|---:|---:|---:|
| Written | 60 / 57 / 55 | 1 / 0 / 2 | 0 / 0 / 0 | 59 / 56 / 52 |
| Picked in both orders | 60 / 58 / 54 | 60 / 54 / 31 | 59 / 52 / 39 | 60 / 57 / 52 |
| Picked, with the lead added across orders | 60 / 58 / 55 | 60 / 58 / 52 | 60 / 59 / 51 | 60 / 58 / 56 |

Most of the fall at three steps is a lean towards answering A. Under the mean reset, Gemma answers A in both orders on 26 of the 29 three-step questions it misses (none intact). The last row adds the lead across the two orders, which cancels the lean (guessing would get 30). I counted it after seeing the answers. The lean is about as strong at one step, and the right answer loses about as much of its lead there, but one-step answers start out further ahead, so none of them flips. At three steps, A and B together get a median of only 10% of the probability (98% at one step), so ablated Gemma might well have written something else.

On the 40 sums like (a + b) × c + d, Gemma gets 37 intact, 1 under the mean reset, none under the zero reset and 15 with the random control.

**Why Gemma can’t write them.** The same ablation damages Gemma’s writing far more. On 150 ordinary texts, the likeliest next token stays the same at 64% of positions on Qwen and at 20% on Gemma (zero reset 47% and 7%, random control 80% and 63%). Even a tenth of the mean reset disturbs Gemma more than the full one disturbs Qwen (54% the same). With that tenth, Gemma still writes 55, 54 and 51 of the 60 answers. With three tenths it writes 33, 29 and 26, and with half 18, 16 and 12. So the written answers fall along with the damage to ordinary text, at one step as much as at three. This doesn’t show that Gemma can do without its J-space, because a small share of the reset leaves most of it in place. I don’t know why Gemma is so much more fragile.

Gemma’s wrong answers are fragments and stray formatting. Of the 177, 57 start with the right first letter, such as “Gu” for green or “W” for Walker (about 6 expected by chance, 7 with the letter of the story’s other answer). None names the other answer, while 11 of the 13 mistakes with the random control do. I counted this after seeing the answers. Letting Gemma write 16 tokens doesn’t help (the right word appears in 3 of 60 one-step and 4 of 60 three-step answers), and neither does taking the averages from the other stories (9, 4 and 8 right). Ablated Gemma’s exact words also change with how the questions are batched. The run with 16 tokens gave the same first word as before in only 9 of 120 answers, where my plan asked for at least 110. The counts agree.

<a name="appendix-d"></a>

## Appendix D. The aphasia battery

The behavior I observed so far reminds me of the symptoms of _anomic aphasia_, a language disorder in humans that makes it hard to retrieve the right words when speaking or writing, but does not affect intelligence.

I then looked for inspiration from how clinicians diagnose anomia and applied the tests to ablated Qwen. Turns out the Text Aphasia Battery (TAB) ([Roll et al. 2025](https://arxiv.org/abs/2511.20507)) has already adapted clinical aphasia tests to benchmarks for LLMs. I expanded their battery and added my naming questions.

For ablated Qwen on the expanded TAB, naming falls from 100% to 48%, while repetition (100%) and word comprehension (97%) hold. In both of those the answer is a word on the page. Random damage matched on naming loss breaks both on the heavy band (23% and 50%) and is anomic on layers 48–59. But sentence comprehension falls from 93% to 77% under the mean reset. Picking which of two listed facts is true of a described thing falls from 99% to 83%. On the heavy band, two of four LLM raters first chose transcortical sensory aphasia (which adds poor comprehension) and the other two declined to classify it, while in a re-rating two of the three Claude raters chose anomic. On J++, naming falls to 21%, repetition to 70% and word comprehension to 60%.

So comprehension is still lightly affected by J-space ablations, and the LLM raters’ re-rating from transcortical sensory aphasia the first time to anomic aphasia later shows rater instability. Both weaken the strength of this evidence towards the anomia claim.

**Weak evidence for the anomia analogy.** The strongest evidence for anomia is how well repetition and word comprehension hold up compared with the matched random damage control. But the evidence is weaker on J++ ablations. And on later layers (48–59) alone, random damage can also look anomic.

I pooled the five original items and 25 added items per short test. Word comprehension required writing the right one of six listed words without any of the others. For sentence comprehension I scored the first word, yes or no. For repetition I ignored case, outer quotes and final punctuation.

| Qwen, layers 28–59 | Naming /153 | Repetition /30 | Word comprehension /30 | Sentence comprehension /30 |
|---|---:|---:|---:|---:|
| Intact | 153 | 30 | 30 | 28 |
| J-lens mean reset | 74 | 30 | 29 | 23 |
| Noise calibrated on naming | 69 | 7 | 15 | 26 |
| J++ mean reset | 32 | 21 | 18 | 21 |

I calibrated the noise on half the names and report the first seed. On layers 48–59 alone, all three Claude raters in the re-rating labeled both the J-lens reset and the separately calibrated noise anomic. These labels describe a resemblance to human symptoms (Runs 49, 54 and 59). The separate property test (99% to 83%) used layers 29–59 (Run 20).

<a name="appendix-e"></a>

## Appendix E. Swaps, and what counted as a switch (Section 4)

I also tried swapping two concepts’ J-vectors, instead of ablation. I tried this on 77 entities that the prompt describes but never names, such as "the country where the Eiffel Tower is located" (France), following Gurnee et al.'s swapping procedure.

| Answers that follow the swap                                   | Qwen | Gemma |
| -------------------------------------------------------------- | ---: | ----: |
| Writes a fact about the entity                                 |  91% |   66% |
| Yes or no on a property                                        |  19% |    5% |
| Picks the fact by letter (averaging the lead over both orders) |   5% |    0% |

The swap rarely changes either model’s pick, though it cuts the original option’s average logit lead by 41% on Qwen.

**Are Qwen's picks movable at all?** I constructed 68 prompt pairs with matching token lengths for the same set of entities. The swap flipped 62 written answers but just 1 pick.

I also tried steering with a one-way push in J-space toward the other entity. This flipped 33 written answers and 2 picks. Doubling the steering strength flipped 63 and 22. Transplanting the other description’s activations flipped 67 and 43.

**77 entities (Runs 43, 45 and 47).** I screened the 77 entities separately for each task. The first content word matched the alternative’s fact in 63/69 cases on Qwen and 44/67 on Gemma. The other letter won on average across orders in 4/74 and 0/75 cases. Qwen’s mean lead for the original letter fell from 9.40 to 5.57 logits. For properties I kept cases where the model’s intact judgments differed between entities and weighted the two directions of change equally.

**68 prompt pairs (Run 62i).** Of 76 directed pairs with matching token lengths, 68 passed both intact tests. I counted a written switch when the alternative’s first token won and a pick when the alternative won in both option orders.

- **Swap.** At blocks 24–59, I took the two J-space coordinates from the intact run and put them back in reverse order, from the start of the description through prediction, skipping the printed options.
- **Steering.** At blocks 24–39, on the description alone, I subtracted the projection onto the original entity’s unit J-vector and added the same amount along the alternative’s unit J-vector. For the 2× run I doubled each push computed in the 1× run.
- **Transplant.** Once, after block 24, I copied the other description’s full activations at the tokens where the descriptions differed.

*The next two paragraphs were written by Claude.*

**Story chains (Runs 62c and 62d).** On Run 21’s stories I swapped the unit J-vectors of the middle entity and of the other chain’s middle entity (bathroom and pantry in one story) on layers 24–59, holding the swapped coordinates fixed. A switch means the top token is the other chain’s answer. None of 60 two-step answers switched with the swap applied from the question on, at every token, or at the story tokens that state the middle entity, at natural or double strength. Three-step answers switched in 1 or 2 of 60, the same as with no swap. Swapping the two answers instead switched 50 of 60 two-step answers.

Run 62d used the 52 stories whose two middle entities start with different letters. Asked to name the middle entity, Qwen followed the swap in 23 of them, and in 46 at double strength. I read the J-lens at layers 24, 28, and so on to 48, then 52, 56 and 59. On the chain question, the middle entity’s median rank at the last token was 312 at layer 59 and 6,913 or worse at every earlier layer. At its best token in the question, it was in the top ten in 0 of 52 stories through layer 48, then in 4, 24 and 40. On the naming question its median rank at the last token was 179, 1 and 1 at layers 52, 56 and 59. These runs saved averages only and used one seed.
