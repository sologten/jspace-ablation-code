# LW600 Run 53 pre-registration, addendum 3 (a crash before any condition ran)

Written after the smoke calls of Run 53b passed every stopping check of addendum 2 and after Gemma's production call crashed about a minute into the container, before any condition ran. No production result exists for either model. The pre-registration and addenda 1 and 2 are unchanged.

## What the orchestrator has seen

The builder's report of Run 53b: the new checks' numbers in the smoke calls, the clean model's letter numbers and most likely next tokens, timings, cost, and the error. No accuracy under any arm.

## What happened

`KeyError: 'answer_opt'` in the loop that builds each kept item's information. Every harness prompt has an entry in the checked foil file, including the 39 prompts that have no foil (addendum 1, rule 3). Those entries have no option fields. The code read the options whenever an entry existed. The twelve smoke items all have foils, so no smoke call could reach the fault. The builder stopped, did not rerun, and did not start Qwen's production call.

## What is authorised

- New file names (`run53c_*`, app `lw600-r53c`). The only change to the probe is the one condition that reads the options only when the entry has foils.
- Before any spawn, a CPU test builds the item information for every kept item of both models from the real foil file and the real item files, so that a fault of this kind in the production item set shows without a model.
- One production call per model. No new smoke call: no value of the smoke calls depends on the changed line. Gemma first, then Qwen.
- One reported addition, without a rule: in each production call, W2 under the mean target is run a second time on one band (24 to 38 on Gemma, 28 to 59 on Qwen) with its items put into different batches by the fixed shuffle of addendum 2. Reported: accuracy in both layouts and the number of items whose right or wrong status differs. The smoke calls showed that a different batch layout alone moves the edited activations at the last layer by a median of about a tenth of their norm, the same as the difference between the choice prompts and the written prompts. This addition measures what that does to scores per item. The first layout is the one of record.

## Cost

Spent on Run 53 and 53b so far: $1.11. Two production calls at a worst case of $3.95 each. Worst case for the run $9.01, inside the $11.00 of addendum 2. The arithmetic is written into `experiments/lw600/run53c_calls.txt` before each spawn. On a mechanical failure the builder stops and reports.
