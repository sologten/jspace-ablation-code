# LW600 Run 86, addendum 1: do Qwen's sums survive only because it splits numbers into digits?

Written 2026-12-25, about 18:20 UTC, after Run 86's results were read and before any code of this test exists. The file-system time of this file is the record. This file is not edited after that.

## Why

Run 86 found that Qwen's word problems hold under the ablation (127 of 300 intact, 129 mean reset, 115 zero reset, 123 random). There is a dull reason why they might. The J-space has one vector per token. Qwen and Gemma split every number into digits, so a hidden result like 42 has no J-vector of its own, and the ablation cannot remove it. Claude's J-space does show whole numbers. The paper reads 21, 42 and 49 in it on "( 4 + 17 ) * 2 + 7 =".

All 40 sums in the post's first table have a two-digit hidden result, so the same doubt applies to that row.

## What had been seen when this was written

- All of Run 86.
- A split of Qwen's multi-step questions in Run 86 that was not planned. Where every hidden result is one digit (143 questions, 120 of them the own problems at two and three steps), 71 intact, 60 mean reset, 50 zero reset, 74 random. Where some hidden result has two or more digits (246 GSM8K problems), 94, 97, 89 and 93. So the loss seems to sit where the hidden results do have J-vectors.
- Qwen on the post's 40 sums, 40, 38, 38 and 38 (Run 79), and on 40 easy sums, 40 in every arm.

## Question sets, Qwen only

1. **One-digit sums.** 60 sums "(a - b) x c + d" with any mix of plus and minus, asked with one, two and three operations (180 questions). Every hidden result and every answer is one digit, so each has J-vectors. No result is written in the question. Plain text with two worked examples, as the post's sums.
2. **The post's 40 sums** again, whose second hidden result always has two digits.

## Arms

The four of Run 86 (intact, mean reset, zero reset, random). Then the same three edits with only the single likeliest next token spared instead of the ten likeliest. When the answer is a number, the ten likeliest next tokens may be the ten digits, and then the usual edits leave every digit alone at the place where Qwen answers.

## Also measured, without a rule

In the intact model, how often the hidden result's digit is among the ten J-vectors that the edit removes, from the closing bracket on, against digits that are neither written in the question nor a result. This shows whether the ablation touches the hidden results at all.

## Checks, read first

1. The post's sums. Intact within 2 of 40, mean reset within 2 of 38, zero reset within 2 of 38.
2. The edits equal the library's and the earlier code's, as in Run 86.
3. Intact Qwen gets at least 48 of 60 at every number of operations on the one-digit sums. Below that the set is reported but not read.

## Readings

Level at three operations, SPECIFIC and MORE STEPS, MORE LOSS as in Run 86. The first table's arms (ten spared) decide. The arms with one spared are reported beside them.

- **Mean reset and zero reset both HOLD.** Digit splitting does not explain why the sums survive. The sums row and the word problems stand as they are.
- **Either one FALLS PARTLY or COLLAPSES, and SPECIFIC.** Qwen's sums survive only while the hidden numbers are out of the ablation's reach. The sums row and the word problems then say little about the J-space, the post has to say so, and its claim about facts in the prompt rests on the stories.
- **A fall that is NOT SPECIFIC.** Nothing follows about the J-space. The post mentions the digit splitting as an open doubt.
- If only the arms with one token spared fall, the post says that too.

The stories are not touched by this doubt. Their hidden steps are words, and the middle one could be read in the J-space in 40 of 52 two-step stories.

## Forecast

| One-digit sums, three operations | HOLDS | FALLS PARTLY | COLLAPSES |
|---|---:|---:|---:|
| Mean reset | 0.45 | 0.40 | 0.15 |
| Zero reset | 0.30 | 0.40 | 0.30 |

## Budget

One call, about 6 minutes, about $0.60. Limit 8 minutes plus 90 seconds to start, worst case $0.90. Run 86 used about $2.20, so the total stays under its cap of $4.00.
