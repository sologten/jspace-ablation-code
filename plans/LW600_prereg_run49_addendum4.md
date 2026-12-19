# LW600 Run 49 addendum 4 (cost cap)

Written on 2026-12-03 at about 02:16 UTC, after the smoke call and before the production call. The pre-registration and addenda 1 to 3 are unchanged.

The smoke call passed every mechanical check. Its timings put the production call at about 46 minutes, more than the pre-registration's cost cap allows (the cap was set from a step time that turned out too low: a step of Run 44's loop costs about 0.44 s plus 0.39 ms per token in the batch). The builder stopped and reported, as the rules say.

The orchestrator raises the Modal cap for Run 49 from $4.40 to $6.20, of which $0.52 is already spent on the smoke call. Nothing about the experiment changes: one production call, the same arms, items, limits, order and scoring. The arithmetic for the new timeout is written into experiments/lw600/run49_calls.txt before the spawn.
