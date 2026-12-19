# LW600 Run 54 pre-registration, addendum 1

Written after Run 54's smoke call and before any production call. The time at which this file is committed to the project folder is the record. The pre-registration is unchanged.

## What happened

The smoke call passed all nine reproduction checks (Run 49's CONTROL and HEAVY naming, HEAVY's short subtests, the matrices of Run 50b for INTACT and HEAVY, and Run 24's random-basis naming at k 8 and k 16, all item by item). With its timings the production call is projected at about $7.70 to $9.08 in the typical case (21 doses, 5 battery arms), and at $12.04 to $14.53 if the dose search needs every allowed step and every arm on 28 to 59 is BRACKETED. The second is above the $9.00 cap, so the builder stopped before the production spawn, as instructed. Stage 1 and stage 2 have not run. The smoke call ran a few single arms for timing (naming under RAND-NOISE at one dose per band and RAND-BASIS at two doses, and one battery arm). Those numbers were seen. They are not results of the run, and they do not enter the dose search, which starts from the pre-registered ladders.

## What is settled

1. The cap is raised to $13.00 for the run, smoke call included. The production call gets the timeout that this cap allows, with the container guard below it.
2. So that the cap holds whatever the dose search does, the production call works in this fixed order and saves after each step:
   1. Stage 1 for 28 to 59, both generic lesions, target 0.484, then target 0.268.
   2. Stage 2 for RAND-NOISE and RAND-BASIS on 28 to 59 at the mean target's naming (the battery, the matrices and the extra readers).
   3. The seed repeats for those two arms.
   4. Stage 2 for RAND-NOISE and RAND-BASIS on 28 to 59 at the zero target's naming.
   5. Stage 1 and stage 2 for RAND-NOISE on 48 to 59.
   6. The second dose of any arm on 28 to 59 that is BRACKETED, in the order of steps 2 and 4.
3. If the guard is reached, the steps not yet done are NOT RUN. An arm that is NOT RUN gets no label, and the draft says so. Nothing is respawned without a new authorisation.
4. Nothing else changes: lesions, ladders, search rule, readers, readings, labels and judging are those of the pre-registration.

## Cost

Worst case $13.00, with the arithmetic written into `experiments/lw600/run54_calls.txt` before the production spawn. On a mechanical failure the builder stops and reports.
