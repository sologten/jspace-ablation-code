# LW600 Run 58, pre-registration: do the picks, the avoid-a-word result and the swap's split hold on the J++ lens?

Written 2026-12-12 UTC, before any Run 58 call and before any Run 58 file was run on a model. The time at which this file is written to the project folder is the record. This file is not edited after that. Changes go into addenda.

## Why this run

Every numbered run of lw600 uses the released J-lens for Qwen3.6-27B (qwen-n1000). Ayonrinde and Lindsey (2026) report that this lens does worse than one they fitted, and they published a J++ lens for the same model. A reader of the post will ask whether its main pattern is a property of a weak lens.

The earlier battery (paper_A/jabl, 2026-11-29) already ran the broad ablation with both lenses on the same written items. On Tang's two-step questions (680 items) the mean reset leaves 0.66 with the J-lens and 0.46 with J++, with random controls of 0.89 and 0.88. On 48 one-step capitals it leaves 0.67 and 0.35. So written answers fall further on J++. Those runs have no pick, no swap and no avoidance question. Run 58 runs those three.

## What had been seen when this was written

- Every result of the J-lens runs that Run 58 repeats (Runs 44, 12a and 45), with their summaries.
- The J++ results of the earlier battery on written answers, as above.
- The published figures of Ayonrinde and Lindsey. Swap success 59.7% with J++ against 49.3% with the J-lens. In the avoid-a-word test a rise of 0.36 points beyond control with a J-lens (not significant) and 2.8 points with J++.
- Not seen, because it does not exist. Any pick, any yes-or-no reader, any avoidance question or any swap reader under an edit made with the J++ lens in these designs.

## Design

Three earlier runs are repeated with the lens changed and nothing else. The code is the base run's own, imported unchanged. `run58_probe.py` sets the lens entry of `lesion_formats.MODELS["qwen27"]` to the J++ file in memory before the base function is called, and the base function loads it through its own loader. A recorder notes which file was loaded, and the call fails if it was not the J++ file.

| Test | Base run | Base function | What is repeated |
|---|---|---|---|
| names | Run 44 | `run44_probe._run20` | The 153 naming items and their readers under the clean model, the mean reset on layers 29 to 59, its random control and the zero reset on layers 28 to 59 |
| avoid | Run 12a | `run12a_avoid._run12a` | Naming against avoiding on 208 passages, every arm of Run 12a |
| swap | Run 45 | `run45_probe._run45` | The exchange of two entities' coordinates and its readers, every step of Run 45 |

- Lens. `neuronpedia/jacobian-lens`, file `qwen3.6-27b/jpp/Salesforce-wikitext/Qwen3.6-27B_jpp_lens.pt`, revision main. It is the file the runs of 2026-11-29 used.
- Model, items, prompts, readers, scoring, class means, bands, seeds, the ten directions and the skip rule of ten are the base runs'. The clean model does not depend on the lens.
- Two more changes, both declared here. In names the logit-lens arm is left out, since it does not use the lens. In names the text-damage pass on chat-wrapped texts, which Run 44 ran for the zero reset only, also runs for the mean reset and its random control, because Run 44 took those two from a J-lens run.
- In avoid the concept's token set is chosen by Run 12a's rule (cosine of lens vectors at least 0.4338 at six of the ten layers 50 to 59, at most 64 tokens) applied to the J++ vectors. The threshold was calibrated on the J-lens and is not changed. Set sizes are reported beside Run 12a's.
- Results go to new directories on the volume (`<stage>_r58jpp` under the base run's directory). No earlier file is written.

Code. `experiments/lw600/run58_probe.py`, `run58_launch.py`, `run58_cputest.py`, app `lw600-r58`. No earlier file is edited. The analysis runs the base runs' own analysis scripts, unchanged, on the J++ results in a copy of the folder layout, so that every score is computed by the code that computed the J-lens score. `run58_analyze.py` then sets the two lenses side by side. It is finished and tested on the smoke results before any production call and not changed after the first production call is spawned.

## Scores and readings

Each reading is fixed here. Every score is reported whichever way it comes out.

**Names (the main question).** The post's claim is that the ablated model still picks the names it can no longer write.

- NAME, the share of the 153 items named in writing under an arm. LOST, the items not named under that arm.
- PICK, the share of an arm's LOST items whose name is picked from two lettered options in both orders (Run 44's RECOG rule).
- Reading for the J++ mean reset. PICKS SURVIVE if PICK is at least 0.90. PICKS PARTLY LOST if it is at least 0.60 and under 0.90. PICKS LOST if it is under 0.60.
- The reading needs damage and a sound control. If fewer than 40 items are LOST it carries the note LITTLE DAMAGE. If the random control picks under 0.95 of all 153 items it carries the note CONTROL DAMAGED.
- The same three labels are given for the zero reset, beside the first.
- Reported beside, with no label. Four lettered options, the written choice between two and between four listed words, and the yes-or-no check, as Run 44's analysis prints them. The share of the intact pick margin that is kept. NAME under each lens on the same items with a paired bootstrap interval of the difference. The flip rate and KL on chat-wrapped text under each arm, beside the J-lens figures on record.
- The J-lens figures for comparison are Run 44's. NAME 0.497 under the mean reset and 0.268 under zero. PICK 1.00 of the 77 items lost under the mean reset. Under zero the pick is right for 0.993 of all 153 items. Run 44's analysis prints its readers on the 77 items the J-lens mean reset loses. `run58_analyze.py` computes PICK on each arm's own LOST items, for both lenses, from the per-item records.

**Avoid.** The paper's result is that removing a concept's own early directions makes the model say the concept more when told to avoid it, while naming on request is unchanged.

- dP_excl, the probability of the concept under the avoidance question with the concept's own vectors reset to the mean on layers 29 to 39, minus the same with another concept's vectors reset. dP_incl, the same difference under the naming question. Both with Run 12a's paired bootstrap interval.
- Reading. THE RISE REPEATS ON J++ if the interval of dP_excl is above 0. NO RISE if it covers 0. REVERSED if it is below 0.
- NAMING SPARED if the lower end of the interval of dP_incl is above −0.05. NAMING COSTS otherwise. The paper's dissociation is repeated only with THE RISE REPEATS and NAMING SPARED together.
- If the median size of the concept's token set differs from Run 12a's by more than a factor of two, the reading carries the note SET SIZE DIFFERS.
- The J-lens figures for comparison are Run 12a's. dP_excl 0.0626 (0.0425 to 0.0841) and dP_incl −0.121.
- Reported beside, with no label. Every arm of Run 12a's table, the late band, the ten-vector arm with its matched control, and the zero reset.

**Swap.** The post's claim is that the exchange changes what the model writes about an entity and mostly not what it judges true of it.

- WRITE, the share of described free answers that follow the exchange (Run 45's prod1|D on Run 43's gate, arm IX|WS). JUDGE, the share of yes-or-no judgements of a property that follow it (Run 45's F for PROP type D, arm IX|WS).
- Reading. THE SPLIT HOLDS ON J++ if WRITE minus JUDGE is at least 0.40. THE SPLIT NARROWS if it is at least 0.15 and under 0.40. NO SPLIT if it is under 0.15.
- If WRITE is under 0.50 the reading carries the note WEAK EXCHANGE, since an exchange that does not move the written answer says little about judgements.
- Run 45's own pre-registered readings (PROP types D and N, LETYN, IDYN, the exchange at the slot only) are printed as its analysis computes them.
- The J-lens figures for comparison are Run 45's. WRITE 0.91, JUDGE 0.19, and 0.16 for the anchor yes-or-no reader.
- Run 45's analysis compares the exchange with Run 43's stored codes and asks for 0.95 agreement. Under another lens that check is expected to fail and is not a stopping check here.

## Smoke calls and stopping checks

One smoke call per test, with the base run's smoke settings. A production call is spawned only if all of these hold for its test.

1. No error and no skipped arm or step.
2. The recorded lens load names the J++ file, and the result's lens revision is main.
3. The clean model's records equal the base run's smoke call item for item, where that call's result is on disk. One differing item in twelve is tolerated, the drift between containers that Run 57 measured. More than that stops the test.
4. The share of the activation norm removed under each J++ arm is above zero and not equal to the J-lens smoke call's.
5. For swap, the clamp error is under 1e-4 on every arm and the position checks of Run 45 pass.

If a check fails, the cause is found and written into an addendum before a second smoke call. A test has at most two smoke calls and one production call.

## Budget

Worst case of a call is its Modal timeout plus 90 seconds, at $0.095 per container-minute. One smoke and one production call of every test is at most $11.73. The cap for the whole of Run 58 is $30.00, and the launcher refuses a call that would pass it. The base runs billed $1.67, $1.44 and $0.84.

## What a result would change

- PICKS SURVIVE on J++ would mean the post's main pattern holds on the better lens, with written answers falling further. The limits of the post would then say so.
- PICKS PARTLY LOST or PICKS LOST would mean part of the pattern is a property of the released lens. The title and the fourth TL;DR point would have to change.
- NO RISE in avoid would agree with the published J-lens result and remove that test from the case that the J-space is more than an output stage. THE RISE REPEATS would support it on the lens the published run found it with.
- NO SPLIT in swap would remove the post's ranking of the swap as its strongest evidence.
