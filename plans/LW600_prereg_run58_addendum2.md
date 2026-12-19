# LW600 Run 58, addendum 2. The two-step answers on the J++ lens (Run 58b)

Written 2026-12-12 at 05:57 UTC, before any call of Run 58b.

What I had seen when writing this. The three smoke results of Run 58 (addendum 1). The production calls of Run 58 were running or just finished. I had read none of their results.

## Why this is added

Run 58 asks whether Qwen still picks the names it cannot write when the J++ lens picks the directions. The post's claim about reasoning rests on a second table, the paper's two-step questions (Run 53). Under the J-lens mean reset Qwen writes 38 of 75 two-step answers and picks 72, and it picks 35 of the 37 it does not write. No run has asked that question with J++. The earlier battery shows only that written two-step answers fall further with J++.

## What runs

Run 53c's harness on Qwen3.6-27B, called as it is (`run53c_probe._run53c`, which runs Run 52's harness with the insertions of Runs 53, 53b and 53c). Same items, foils, accepted forms, class means, batches, edits and seeds.

- One change, in memory. The lens file, as in Run 58. `run34_probe.import_old()` returns the old script as a cached module. Its entry `MODELS["qwen27"]["jlens"]` is set to the J++ file before the harness starts. The wrapper records every lens load and raises if the last one is not the J++ file.
- Four conditions, passed in `conds53`. The clean model, then on the heavy band (layers 28 to 59) the mean reset (`HEAVY|L0mean`), the harness's random control (`HEAVY|rand_raw`) and the zero reset (`HEAVY|L0zero`). Run 53c ran 38 conditions. The other 34 are left out.
- Tag `_r58jpp`, so results go to a new directory on the volume.
- The smoke call passes `full_clean` false. That step checks the clean model on every item. It does not use the lens and Run 53b did it.
- New files only. `run58b_probe.py` (app lw600-r58b, functions twostep_smoke and twostep), `run58b_launch.py`, `run58b_cputest.py`, `run58b_analyze.py`, `run58b_calls.txt`.

## Scores and readings

Definitions are Run 53's, taken from `run53_analyze.py` by import.

- K, the kept items. A two-step item with a checked wrong option, written right in eight tokens by the clean model, and picked right by the clean model. Computed on this call's own clean condition.
- WRITTEN, the items of K whose accepted answer appears in the eight written tokens under an arm.
- PICK, the items of K where the right letter leads in both orders under an arm.
- LOST, the items of K not WRITTEN under an arm. PICK OF LOST, the share of an arm's LOST items that are PICKED.
- Reading for the J++ mean reset. PICKS SURVIVE if PICK OF LOST is at least 0.90. PICKS PARTLY LOST if it is at least 0.60 and under 0.90. PICKS LOST if it is under 0.60. The thresholds are those of the names test.
- Notes. LITTLE DAMAGE if fewer than 20 items are LOST. CONTROL DAMAGED if the random control PICKS under 0.85 of K. LETTERS LOST if the median of P(A) plus P(B) on K under the mean reset is under 0.3, which is Run 53's own rule for an unreadable choice.
- The same labels for the zero reset, beside the first.
- Reported beside, with no label. The first-token score. The pick counted by the summed margin. WRITTEN and PICK under each lens on the items kept by both calls, with a paired bootstrap interval of the difference (items resampled, 2,000 draws, seed 0). The norm removed by each arm. The random control of this call against the stored one, item by item. The harness's second pass of the mean reset in a shuffled batch layout.

The J-lens figures for comparison are Run 53c's, from `results/lw600/run53c_parts/qwen27_run_r53c.json`. K is 75. The clean model writes 75 and picks 73. The random control writes 71 and picks 71. The mean reset writes 38 and picks 72, with 35 of 37 LOST items picked. The zero reset writes 6 and picks 61, with 56 of 69.

A caution fixed in advance. Run 53 found that Qwen's results on this harness are not bit-matched across batch layouts. Re-batching changed the status of 12 of 107 items on one band. So a difference of a few items between lenses is inside the harness's own noise. I will read the J++ figures against that.

## Smoke call and stopping checks

One smoke call (the first 16 candidates, the four conditions). Production is spawned only if all of these hold.

1. No error and no skipped condition.
2. The recorded lens load is the J++ file at revision main.
3. The clean condition equals the stored Qwen smoke of Run 53b (`results/lw600/run53b_parts/qwen27_smoke_r53b.json`). First-token results and the leading letter of each choice row, with one row in twelve tolerated.
4. The norm removed by the mean reset is above zero and is not the stored J-lens value.

If a check fails I stop and find the cause. At most two smoke calls and one production call.

`run58b_analyze.py` is finished and tested before the production call, on the smoke result and on the stored J-lens production file in place of the J++ file. On the stored file it must return the J-lens figures above. It does not change after the production call is spawned.

## Budget

Smoke, Modal timeout 420 s, worst case $0.81. Production, Modal timeout 900 s, worst case $1.57. With Run 58's six calls ($11.73) the worst case of everything is $14.11. The cap for Run 58 and Run 58b together stays $30.00. The launcher counts both calls files and refuses a call above it.
