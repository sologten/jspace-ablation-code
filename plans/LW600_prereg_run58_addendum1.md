# LW600 Run 58, addendum 1 to the pre-registration

Written 2026-12-12 at 05:47 UTC. The three smoke calls had returned and been read. No production call had been made.

This addendum corrects one error of mine in `LW600_prereg_run58.md`, records the smoke review, and freezes the analysis script. It changes no arm, no item, no score and no threshold.

## 1. A wrong label in the pre-registration

The pre-registration calls the arm `rs|29-59|k10|chat` the mean reset's random control. That is wrong. The arm is Run 44's readout-safe reset. It is the mean reset on layers 29 to 59 with one change. Of the top 256 readout candidates it spares every token whose direction has cosine 0.4338 or more with the direction of an intact top-10 next token, then resets the first ten that remain. It is a second J-space lesion, not a control.

The same wrong words are in the docstrings of `run58_probe.py`, `run58_launch.py` and `run58_cputest.py`. Those files stay as they are, because the probe's hash is recorded in every result. The code they run is Run 44's, unchanged, so what ran is what Run 44 ran. Only my name for the arm was wrong.

What follows from the correction.

- The names call has no random control. Run 44 had none either. The post's control row for names comes from Run 49, which is a different call.
- The note CONTROL DAMAGED cannot be computed as written. It is withdrawn. No other note or label changes.
- The readout-safe reset is reported beside the other arms with no label.
- The text-damage pass that the pre-registration added for "the mean reset and its random control" ran for the mean reset and the readout-safe reset.

I made this correction after seeing the smoke results below. The smoke call has 12 naming items, 10 of them kept. Nothing in it bears on which label the production run will get, since the labels and their thresholds stand as written.

## 2. What the smoke calls showed

All three calls ended without an error or a skipped step. Wall time 2.6, 1.9 and 1.7 minutes.

| Stopping check | names | avoid | swap |
|---|---|---|---|
| No error, no skipped arm or step | pass | pass | pass |
| The lens loaded is the J++ file, revision main | pass | pass | pass |
| Clean records equal the base run's smoke call | 0 of 195 rows differ | 0 of 32 prompts differ | 0 of 168 leaves differ |
| Norm removed is above zero and differs from the J-lens call | 0.0563 against 0.0411 | 0.0260 against 0.0204 | 0.0115 against 0.0089 |
| Swap only. Clamp error under 1e-4, position checks, identity check | | | 3.6e-07, pass, pass |

Three clean readers of the names call show margins that differ from the stored call by up to 0.26 logits with the same answer on every row. The clean pass does not use the lens, so this is run-to-run numerical noise.

The avoid call builds each concept's token set with a cutoff calibrated on the J-lens. With J++ the median set has 12 tokens against 9. That is inside the factor of two the pre-registration allows before the note SET SIZE DIFFERS.

The swap analysis of Run 45 compares its codes with Run 43's stored J-lens codes. That anchor fails on J++, as the pre-registration expected. It is not a stopping check.

Smoke figures, for the record only. Ten naming items, sixteen concepts and eight properties are too few to read.

- Names. The J++ mean reset names 5 of 10 and picks 5 of its 5 lost names. The zero reset names 1 of 10 and picks 8 of 9.
- Avoid. Own early directions removed with a mean target give 0.167 against the control's 0.045 on the avoidance question.
- Swap. Free answers follow the exchange on 7 of 7 items. The judged statements follow on 0 of 8.

## 3. The analysis script is frozen

`experiments/lw600/run58_analyze.py`, sha256 `5935f921e5dbcd69078211aedbc50f6866fd0bad8bc97e5fb150fe70a3224586`. It runs the three base analysis scripts unchanged on the J++ results and adds the readings of the pre-registration. It will not change after the first production call.

Tested two ways before this was written.

- On the smoke results, in a copy of the folder layout outside the workspace.
- On the stored J-lens production results put in place of the J++ files. It returned Run 44's figures (76 of 153 named, 77 lost, 77 of 77 picked), Run 12a's (0.0626, interval 0.0425 to 0.0841) and Run 45's (0.913 written, 0.187 judged).

## 4. A random control for names, if budget allows

A size-matched random push on the J++ mean reset's band, with its size calibrated to that arm's norm removed, may be run as a separate call after production. It would follow Run 49's control. It gets its own addendum before its first call. Its only use is the control row beside the names figures. It changes no reading above.
