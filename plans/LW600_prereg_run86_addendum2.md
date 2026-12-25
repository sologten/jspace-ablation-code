# LW600 Run 86, addendum 2: why does the ablation break Gemma's stories and not Qwen's?

Written 2026-12-26, before any code of this test exists. The file-system time of this file is the record. This file is not edited after that.

## Why

The owner read the Gemma result of Run 86 and asked two things. Is it right, since earlier Gemma results looked better? And why are the two models so different?

Stories written at one, two and three steps, of 60, under the mean reset. Qwen 59, 58, 55. Gemma 1, 0, 2.

There are two kinds of answer. The same ablation may simply do more damage to Gemma, whatever the task. Or Gemma may do these stories in its J-space while Qwen does not.

## What had been seen when this was written

- All of Run 86 and addendum 1, and every raw Gemma answer to the easy sums and to the one-step stories.
- November runs. On ordinary text the likeliest next token stays the same at 65% of positions on Qwen and 26% on Gemma under the mean reset, at 48% and 8% under the zero reset, at 78% and 61% with random edits (`paper_A/jabl/results/fig22_rep_*`, slightly different layers). Copying a word from a passage, 60 of 60 intact, 56 on Qwen and 0 on Gemma under the mean reset. There, editing only the text before the last token costs Gemma everything and Qwen nothing.
- An unplanned count. 57 of 177 wrong written story answers of ablated Gemma start with the right first letter ("Gu." for green, "W." for Walker), against about 6 for shuffled answers.
- Easy sums on Gemma, 21 of 40 in the older run and 4 of 40 in Run 86. The older run spared one token, not ten, and took its averages from the sums, not from other text.
- Not seen, because it does not exist: any partial reset on either model, any story answer with averages taken from the stories, ordinary text with this run's code.

## The test

**Partial resets.** h becomes h - d P (h - mu), where d = 1 is the post's ablation. Everything else as in Run 86 (ten most active J-vectors, ten likeliest next tokens spared, layers 24 to 57 on Gemma and 29 to 59 on Qwen).

**General damage.** 150 texts from the project's pool, test split, none of the 300 behind the averages, at most 256 tokens, seed 862, as plain text. The share of positions, leaving out each text's first, where the likeliest next token is the same as without the edit.

- Qwen: d = 0.3, 0.5, 1, zero reset, random.
- Gemma: d = 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 1, zero reset, random.

**Gemma's stories, written,** at d = 0.3, 0.2, 0.4, 0.5, 0.1, 0.7, in that order. **Easy sums** at the same d. **Picks** at d = 0.3, 0.2, 0.4, 0.5. The scores at d = 0 and d = 1 are those of Run 86.

**Matching.** The first matched d is where Gemma's share on ordinary text equals Qwen's under the mean reset. The second is where it equals Qwen's under the zero reset. Straight lines between the measured d. Gemma's story scores are read at the matched d, also on straight lines.

**The older setup.** Easy sums on Gemma with averages from the other half of the sums, with one token spared, and with both. Stories on Gemma with averages from the other half of the stories.

## Readings

At the first matched d, against intact Gemma (60, 57, 55).

- **SAME.** Gemma keeps at least 0.90 of its one-step and of its three-step answers. Then the models differ because the same ablation hurts Gemma more in general.
- **DIFFERENT.** It keeps less than 0.70 at one or at three steps. Then the general damage does not explain it.
- **BETWEEN** otherwise.

The second matched d gets the same labels and is reported beside it. For the picks, the loss at three steps minus the loss at one step at both matched d, against 23 of 60 at d = 1.

Averages from the stories. If one-step stories reach 30 of 60, the Gemma result hangs on which average is used and the post has to say so. Below 15 it does not.

## Limits, known in advance

- A partial reset leaves part of the J-space in place. SAME would not show that Gemma can do without its J-space, only that the stories suffer no more than ordinary text does.
- Damage to ordinary text is one number. Two models can be equal on it and differ elsewhere.

## Checks, read first

1. Gemma's easy sums at d = 1 give Run 86's 4 of 40 (within 2), and intact 40.
2. The edits equal the library's and the earlier code's, as in Run 86.
3. Both old settings together on the easy sums give 21 of 40 within 5.

## Forecast

SAME 0.55, BETWEEN 0.20, DIFFERENT 0.25. One-step stories with averages from the stories: below 15 with 0.75.

## Budget

Two calls, about 6 and 2 minutes, about $0.80. Limits 470 and 180 seconds plus 90 seconds each to start, worst case $1.31. Run 86 and addendum 1 used about $2.50, so the total stays under the cap of $4.00.
