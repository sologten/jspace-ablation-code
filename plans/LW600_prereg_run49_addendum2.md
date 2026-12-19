# LW600 Run 49 addendum 2 (a stronger Gemini judge)

Written on 2026-12-03 at about 01:53 UTC, before any Run 49 Modal call (experiments/lw600/run49_calls.txt did not exist and results/lw600/run49_parts was empty at 01:49:21Z). The pre-registration and addendum 1 are unchanged.

## What is added

The project owner has added a Gemini key and asked for a stronger model where suitable. Two things follow.

1. **A fifth judge of the texts.** `gemini-4-argon`, which Google's model page lists today as its flagship reasoning model. If it cannot be called with the owner's key, `gemini-3.1-pro-preview`. Which one ran is reported. Same prompt as the Gemini judge of addendum 1 (TAB's Appendix D word for word, then the conventions block, then the eliciting prompt and the text), one text per call, temperature 0 where the model accepts it, the model's default reasoning setting.
2. **A fourth rater in the blind second classification.** The same model reads the eight unnamed records under `PATIENT_INSTRUCTIONS_v1.md`, unchanged, and gives one label per record.

## Roles (nothing in the primary rule changes)

- The primary source for feature rates and for the two judge clauses of the fluency rule stays as addendum 1 fixed it: `gemini-2.5-flash`, the model TAB itself used and checked against human raters, with `gemini-3.8-flash` if that one cannot be called, and the Claude majority if Gemini is not valid for 95% of the texts.
- The stronger model is a check. Reported for it: per-feature rates per arm, agreement with the primary judge and with the Claude majority (kappa and raw agreement per feature), and the fluency rule and labels recomputed under its ratings. If its labels differ from the primary's for an arm, both are stated.
- In the second classification the stated result stays the majority of the three Claude raters. The Gemini rater's label is printed beside it.

## Cost

Gemini calls are billed to the owner's Google account. Modal worst case for the extra calls $0.20, which raises the run's cap to $4.40.
