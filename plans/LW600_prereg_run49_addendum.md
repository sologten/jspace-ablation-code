# LW600 Run 49 addendum 1 (judges)

Written on 2026-12-03 at about 01:45 UTC. No Run 49 code, call or text existed at that time (checked on the device at 01:43:15Z: no run49 file under experiments/lw600 or results/lw600). The pre-registration file is unchanged.

## What is added

At the project owner's request, a fourth judge: Gemini, which is the battery's own judge.

- Model. `gemini-2.5-flash`, the model TAB used, if the owner's key can call it. Otherwise `gemini-3.8-flash`, the current stable Flash model. Which one ran is reported. Temperature 0. One text per call.
- Prompt. TAB's Appendix D judge prompt, word for word, taken from the paper's page by the judge script. Then the conventions block of `JUDGE_INSTRUCTIONS_v1.md`, which the three Claude judges also get. Then the eliciting prompt and the text. No arm and no item index.
- Output. The 19 features, each 0 or 1, as JSON. A call whose output cannot be parsed is retried up to twice.

## Rule

- If Gemini gives valid ratings for at least 95% of the 176 texts, its ratings are the primary source for the per-feature rates and for the two judge clauses of the fluency rule, because that is the battery's own judge and prompt. A text without a valid Gemini rating takes the majority of the three Claude judges. The Claude majority is then the check. It is reported beside Gemini with the agreement between the two (kappa and raw agreement per feature), and the fluency rule and the labels are also given under the Claude majority. If the two give an arm different labels, both are stated.
- Otherwise the pre-registration stands as written. The Claude majority is primary and whatever Gemini returned is reported as partial.

Nothing else changes.

## Files fixed before any text existed

`results/lw600/run49_judge/TAB_rubric_v1.md` (the rubric for the Claude judges, a close paraphrase of TAB's Appendix D written by a separate agent from the paper's page, with its doubts listed), `JUDGE_INSTRUCTIONS_v1.md` (rules and five conventions for the text judges) and `PATIENT_INSTRUCTIONS_v1.md` (rules and label descriptions for the blind second classification). They are committed with this addendum.

## Cost

The Gemini calls are billed to the owner's Google account and are outside the Modal cap. The calls are made from a small CPU container on Modal that reads the key from a named secret. Worst case $0.20 of Modal money, which raises the run's cap to $4.20.
