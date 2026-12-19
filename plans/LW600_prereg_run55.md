# LW600 Run 55 pre-registration

Written before any Run 55 code exists. The time at which this file is committed to the project folder is the record. It was written while the project computer was offline, after a philosophy review of the evidence (`lw600_audits/P32_philosophy_pass.md`) named this as the test the project lacks. It went through one blind design audit (`lw600_audits/AUDIT_run55_design.md`) and a check by the philosophy reviewer, and was revised after them, all before it was committed. This file is not edited after it is committed.

## Why this run

Run 49's profile under the paper's ablation with a mean target is: naming lost, and recognition, verification and choice kept. A defender of the paper can read that profile as what losing the workspace looks like. In blindsight a patient cannot report what is shown and still picks it when forced to choose. Most of what Runs 44, 49 and 50b found spared is a single prompted choice or check with the candidate on the page.

Workspace theory itself draws the line elsewhere. What runs without the workspace is a single routine operation. What needs it is a chain of operations, where the result of one is the input of the next (Sackur and Dehaene 2009, whose chained task ends in a two-way choice). So a test that separates the two readings of the lesion is a chained judgement about a thing the lesioned model cannot name, with no candidate on the page.

- If the content is outside access (the blindsight reading), the chain should fail with the name.
- If the content is there and only the word is lost (anomia), the chain should hold.

Run 45 has the reader for it. A PROP statement gives a description and a property that the description does not state, for example "The country where the Eiffel Tower is located is an island country." The model answers yes or no. It has to get from the description to the entity and from the entity to the property, and no name is offered. Run 45b showed that this judgement depends on the entity (a transplant of the entity's activations moves it 0.59). Run 45 used it under the swap. No run has used it under the ablation.

Two limits are stated now. First, a chain inside one forward pass is not the slow serial chain of the human experiments, and the first link can finish in layers below the lesion. A chain that holds shows the content stays usable by the rest of the model. It does not show that a chain ran through the lesioned coordinates. Second, the paper has no stated criterion for which tasks it calls automatic, so a defender can call any yes or no judgement automatic. The run cannot stop that move. It can only show what kind of task then counts as automatic.

What exists already (searched in `experiments/lw600/` and `results/lw600/` on the project computer before this file was committed). The project has lesion results on judgements that need more than one step, and they mostly hold:
- A property choice on the naming battery (Runs 15 and 20: "Think of '{description}'. Which is true of it?" with a true and a false property as lettered options, both orders). Under the mean-target ablation on 29 to 59 it is right in both orders for 0.818 of the 77 things the model cannot name and for 0.842 of the 76 it can (intact 1.000 and 0.987), with 0.953 of the margin kept.
- The two-step questions of the chat battery answered by letter (Run 20): 91.2% under the ablation against 93.5% intact, with a fall in the margin that is larger for the two-step question than for the same question with the bridge given. The yes or no check of a two-step answer is hit harder (two-step items 0.54 against 0.80, d' 2.26 against 2.98).
- Feeling of knowing (Runs 20 and 25): the lesioned model says it knows the name of 0.88 of the things it cannot name and of 0.29 of made-up things.
- Chains over facts that are on the page (Run 21).
So the claim that the project has no lesion result on a chain is not true of the naming battery. What those results lack is this. The property choice shows both properties on the page, the things are common objects whose description may give the property away, and no reader is free of a lean to yes or no.

What does not exist, and what this run adds: a yes or no judgement of a property with nothing to choose between on the page, scored free of the lean, on the entities of the swap experiments, under the ablation. The same 77 entities then have both results side by side: what the swap does to the name and to the judgement, and what the ablation does to them. PROP and LETYN were run under the swap only (Runs 45, 45b, 47).

## Setup

Run 49's harness on Qwen3.6-27B (edit at every real position at every step, chat class means), with Run 45's 77 described entities (34 countries, 16 cities, 14 people, 13 elements), prompts and readers, unchanged.

Readers:
- NAME-E: Run 43's reader that asks for the entity's name, scored by its rule. The log-probability of the first token of the right name is recorded.
- PROP, type D (described) and type N (the name is given in place of the description): `Is this true? {statement}` with the answer yes or no, read as z, the log-odds of yes at the answer position.
- LETYN: "The name of {description} starts with the letter {L}.", read the same way, for the name's first letter and for one wrong letter drawn with a fixed seed (55). LETYN units are the statements where the intact model's z is at least 1 in size and has the right sign.
- LET: Run 43's free first-letter reader.

Units. Every item and property pair of Run 45's lists that Run 45 did not skip (it skipped pairs where the description states the property), for which the intact model gives the same answer to the type D and the type N statement with z at least 1 in size in both. A unit is a yes-unit or a no-unit by the intact model's answer.

Mask arm (intact model only). Each type D statement is also run with the identifying words of the description replaced by a placeholder ("The country where [something] is located is an island country."). The placeholder versions are written to a data file before any model call. Its AUC and interval are reported. If its AUC is at least 0.65, every Reading 1 label carries the note DESCRIPTION CUES CAN SETTLE THE PROPERTY.

Arms. Stage 1: INTACT, EARLY (24 to 39), LATE (48 to 59), HEAVY (28 to 59), all with the mean target. HEAVY-ZERO (the paper's zero target on 28 to 59). CONTROL (Run 49's random lesion matched on removed norm). Stage 2, after Run 54 has finished: the two generic lesions of Run 54 on 28 to 59 at the doses Run 54 matched to the mean target's naming. If Run 54 found no dose for a kind, that arm is left out.

## Scores

Per arm:
- Named items: the share of the 77 that NAME-E gets right. U is the set of items the intact model names and the arm does not, where the arm's log-probability of the right name's first token is at least 2 nats below the intact model's. Other items that flip are boundary items. They are counted and left out of U.
- AUC: the probability that a yes-unit has a higher z than a no-unit with the same property statement, over all such pairs (units of different items whose intact answers differ). It does not move when the arm makes the model lean to yes or to no, and it cannot be kept up by knowing how often a property is true. Accuracy (the sign of z agrees with the intact model's answer), hits, false alarms and the criterion are reported beside it.
- kept: AUC minus 0.5 under the arm, over AUC minus 0.5 under the intact model, on the same pairs.
- AUC_U and kept_U: the same on the pairs in which the yes-unit, the no-unit or both belong to items in U. Bootstrap over items, 95%.
The same for type N and for LETYN.

## Readings

Labels are computed for HEAVY with the mean target, and separately for HEAVY-ZERO, and both are printed. LATE and EARLY are reported beside them.

**Reading 1. Does the chain hold on what the model cannot name?** U is large enough if it has at least 20 items and its pairs draw on at least 10 yes-units and 10 no-units.
- THE CHAIN HOLDS ON WHAT IT CANNOT NAME: U is large enough, kept_U for PROP type D is at least 0.85, and the lower end of its interval is at least 0.60.
- THE CHAIN FALLS WITH THE NAME: U is large enough, kept_U is at most 0.50, and the upper end of its interval is at most 0.80.
- INCONCLUSIVE: U is large enough and the interval of kept_U contains both 0.50 and 0.85.
- PARTLY: U is large enough and none of the above.
- NOT ENOUGH UNNAMED ITEMS: U is too small. Then, across all 77 items, the relation between the fall in the right name's log-probability and the change in PROP type D z is reported, without a label.

**Reading 1b. Named against unnamed.** Within each arm, kept on the pairs of named items minus kept_U, with its interval. In words. If the chain is as good on the items the arm cannot name as on those it can, naming and the chain come apart item by item.

**Reading 2. Which link fails, if one does?** kept for type N minus kept for type D on the pairs of U, with its interval. In words. No label.

**Reading 3. Is it the operator or the damage?** Stage 2, whatever label HEAVY has. kept_U for PROP type D under each generic lesion, on that lesion's own U and on the items it shares with HEAVY's U, with its share of named items beside it. If the difference from HEAVY's kept_U is at least 0.25 with an interval that excludes 0, the result is SPECIFIC against that kind, with the direction stated. If the interval of the difference lies within plus or minus 0.15, it is NOT SPECIFIC. Otherwise UNCLEAR.

**Reading 4. The lean.** Hits, false alarms and criterion per arm, in words. Run 44 found that the lesioned model refuses right names more than it accepts wrong ones.

**Reading 5. Does the model know the first letter of a name it cannot say?** On U: LETYN's kept, and the share of items whose free first letter (LET) is right. LET's chance level is its mean accuracy when the true letters are permuted across items. If LET on U is above the 95th percentile of that permutation, the draft may say the model has part of the word's form without the word. Otherwise the draft says nothing about the word's form.

**Credences before the run.**
- U is large enough under HEAVY: 0.60.
- Given that, for HEAVY with the mean target: THE CHAIN HOLDS 0.45, PARTLY or INCONCLUSIVE 0.40, THE CHAIN FALLS 0.15. (The property choice of Run 20 kept 0.953 of its margin.)
- For HEAVY-ZERO: THE CHAIN HOLDS 0.20, PARTLY or INCONCLUSIVE 0.45, THE CHAIN FALLS 0.35.
- LET above its permutation level on U under HEAVY: 0.40.
- B = "what the mean-target ablation takes on layers 28 to 59 is the route to the word, and the content stays usable for judgements that need more than one step". Before 0.62. After THE CHAIN HOLDS 0.78. After PARTLY or INCONCLUSIVE 0.57. After THE CHAIN FALLS 0.30.

**What would change the draft.**
- THE CHAIN HOLDS: the draft says that under the ablation the model makes two-link judgements, in one pass, about things it can no longer name, which the blindsight reading of the lesion predicted would fail. It adds the two limits stated above.
- THE CHAIN FALLS: the draft says that the ability to judge a property of the thing goes with its name. The blindsight reading is then compatible with the lesion, and so is nonspecific damage unless Reading 3 says otherwise. The lesion evidence would not support a route to words, and the draft's case would rest on the swap.
- PARTLY or INCONCLUSIVE: the draft gives the numbers and claims neither.
- NOT SPECIFIC in stage 2: the draft says a generic lesion of the same naming loss leaves the chain equally intact (or equally broken), so the result does not single out the J-space.

## Mechanical checks

- Under the intact model, z for every PROP and LETYN statement agrees in sign with Run 45's clean pass and differs from it by at most 0.05.
- The HEAVY arm's naming on Run 49's 153 items, run again here, reproduces Run 49 item by item (0.484).
- At least 60 PROP units, and at least 40 pairs with the same property statement.
If any fails: mechanical failure, stop and report.

## Reported without a rule

Every arm's table. PROP by category. Each arm's share of named items on the 77 and the items shared between arms' U sets. Removed norm over activation norm per arm.

## Cost

One smoke call and one production call for stage 1, and one production call for stage 2. Worst case $4.00 for the run, with the arithmetic written into `experiments/lw600/run55_calls.txt` before each production spawn. On a mechanical failure the builder stops and reports. Only the orchestrator authorises a rerun, under new file names.
