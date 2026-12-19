# LW600 Run 49 addendum 1, erratum

Written on 2026-12-03 at about 01:48 UTC. The addendum file is unchanged.

The addendum says that no run49 file existed under experiments/lw600 or results/lw600 when it was written. That check did not look inside experiments/lw600/data. The builder had written the items file there at 01:41:59Z (experiments/lw600/data/run49_items_v1.json, the prompts copied from the pre-registration). The probe script followed at 01:44:09Z, a few seconds after the addendum was committed (01:43:56Z).

What the addendum relies on still holds. No Modal call had been made and no model text existed. The first Run 49 call and its time are in experiments/lw600/run49_calls.txt.
