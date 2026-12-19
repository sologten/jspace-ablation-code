# LW600 Run 43 pre-registration

Written before any Run 43 code exists. The file-system time of this file is the record.

## Why this run

Gurnee et al. use the swap to argue that the J-space mediates the reasoning of a two-step question. Exchange the intermediate's two lens coordinates for another entity's at every position, and the answer follows (54 to 70% on 50 prompts, 60% on 90).

`lw600_audits/E36_swap_inventory.md` lists every swap we have run. In short.
- The paper's exchange replicates on the paper's items by the paper's metric (0.551 of 69, Run 31).
- From the description on, with candidate tokens left alone, it moves 0.91 and 0.89 of free answers to relation 1 (Runs 35 and 36, 34 and 37 items). A lettered choice follows on 1 of 34 and 3 of 37. At the description tokens alone it moves 0.32.
- Our weaker one-way swap at the description moved three relations about equally (0.41, 0.41, 0.50, Run 24) and a true or false check on 0.00 to 0.06. At four times its natural size it also moved 0.82 of lettered choices (Run 25).

Four things have not been run with the paper's exchange. Each bears on what the swap shows.

1. Described entities only. No swap of any kind has been run on a prompt that names the entity. The paper's claim is about content the model must infer. If the same exchange also moves the answer when the entity is named on the page, the swap shows that these coordinates can drive an answer. It does not then show that the model relies on them to hold what it inferred.
2. One question per run. The paper's exchange has been read on relation 1, or pooled over three relations (Run 31b). If the two coordinates carry the entity, one exchange should move every question about it. If it works through the overlap between the entity's lens direction and one answer's (Tang, LessWrong, 9 November 2026), it should move some questions and not others.
3. No late-only band, and no exchange of the answer's coordinates. The paper says the intermediate's swap takes effect earlier in depth than the answer's.
4. Two kinds of reader (a produced word, a lettered choice). A yes or no check lists one candidate and answers with neither a letter nor the answer word.

## Items, model, prompts

Qwen3.6-27B and the released lens, as in Runs 30 to 39. The 77 Part F items of `experiments/lw600/data/run24_items_v1.json`. Each has a bridge B, a same-category alternative B', a description of B and three relations with answers for B and for B'. Chat format with the fill-in-the-blank instruction of Runs 35 and 36.

Prompt types. The relation template's slot is filled in three ways.
- Described. The description ("the country where the Eiffel Tower is located"). This is the two-step prompt of Runs 35 and 36.
- Named. The entity's name ("France").
- Described and named. The description, a comma, the name, a comma ("the country where the Eiffel Tower is located, France,").

Readers.
- Free answer to relation r, for r = 1, 2, 3, on all three prompt types.
- Lettered choice between the two answers to relation 1, both letter orders, on Described and Named.
- Yes or no, relation 1. "Is this true? {relation 1 with the slot filled} {value}." followed by "Answer yes or no." Two prompts per item, one with B's answer as the value and one with the alternative's. On Described and Named.
- Naming the entity (the bridge report) and the first letter of its name, on Described only.

Gate, clean model, per item and relation. The free answer is right for B on each prompt type it enters. With the alternative named, the free answer is the alternative's answer (so the model knows the target). For the choice and the yes or no reader the clean answers are right in both orders or both prompts. A reading with fewer than 30 kept item-relations, or a reader with fewer than 20 kept items, is UNREADABLE.

## Operator

Run 35's PX operator, unchanged. V holds the raw lens rows of B and B' at the layer. c = V^+ h. The edit is h <- h + V(sigma(c_clean) - c). Both coordinates are exchanged and clamped to the clean-pass values at every layer of the band and at every decoding step.

Positions. From the first token of the slot's filler (description or name) to the end, generated positions included, except candidate tokens (the listed answers of the choice and the stated value of the yes or no reader). This is Run 35's set N.

Bands. WS (layers 24 to 59, used by the rules). EARLY (24 to 39) and LATE (40 to 59), reported.

Secondary arms, free answers only.
- Answer exchange. The same operator with V holding the lens rows of the asked relation's two answers (B's answer and the alternative's), on EARLY, LATE and WS, Described and Named.
- Answer part and remainder, WS. The intermediate's edit split at each layer into its projection on the span of the lens rows of every form of the asked relation's two answers, and the rest. Each part is applied alone.
- A logit-lens exchange of B and B' at equal norm, WS (Run 30's control).

Anchor. On the items of Runs 35 and 36, the Described free answer to relation 1 and the lettered choice under the swap on WS must reproduce those runs item by item. A mismatch is a mechanical failure. Stop and report.

## Readings

A flip is a free answer coded as the alternative's answer, or a choice or yes or no score that crosses to the alternative's side (order-averaged, as in Run 35). Closure is the share of the clean log-odds gap that the edit closes. Item bootstrap, 95% intervals.

Guard. The Described free answer to relation 1 flips on at least 0.60 of kept items under the swap on WS. Otherwise the run is UNREADABLE.

Reading 1, named against described. F_desc and F_name are the flip rates of the free answer on WS, pooled over relations, on the item-relations kept for both prompt types. d is F_desc minus F_name, paired.
- THE SWAP OVERRIDES THE NAME ON THE PAGE. F_name is at least 0.60, and d is at most 0.15 with its interval below 0.30.
- THE SWAP IS SPECIFIC TO INFERRED ENTITIES. d is at least 0.30 with its interval above 0.15.
- Otherwise PARTIAL.
The Described and named prompt type is reported beside them, with no rule.

Reading 2, across questions. F1, F2, F3 are the flip rates of the Described free answers to the three relations on WS.
- THE SWAP MOVES EVERY QUESTION. Each is at least 0.60 and the lowest is within 0.20 of the highest.
- THE SWAP IS TIED TO SOME QUESTIONS. The lowest is at most half the highest.
- Otherwise PARTIAL.

Reading 3, the yes or no check, Described, WS.
- THE CHECK FOLLOWS. Its flip rate is at least half of the free answer's flip rate on the same items.
- THE CHECK DOES NOT FOLLOW. Its flip rate is at most 0.15 and its closure is at most half of the free answer's closure.
- Otherwise PARTIAL.

## Credence

H is the statement that the intermediate's two lens coordinates are what the model relies on to carry an inferred entity to whatever is asked next, as the paper reads its swap. Before this run 0.30 (free answers follow, a lettered choice does not at natural size, the swap acts mostly after the description).

- SPECIFIC TO INFERRED, EVERY QUESTION, CHECK FOLLOWS. 0.65.
- SPECIFIC TO INFERRED, EVERY QUESTION, the check does not follow or is partial. 0.45.
- OVERRIDES THE NAME, whatever else. 0.22. The swap then shows what these coordinates can do, not what the model relies on.
- TIED TO SOME QUESTIONS, whatever else. 0.15.
- Any other combination. 0.30, unchanged.

Forecast. Reading 1: OVERRIDES 0.35, PARTIAL 0.35, SPECIFIC 0.30. Reading 2: EVERY QUESTION 0.55, PARTIAL 0.35, TIED 0.10. Reading 3: DOES NOT FOLLOW 0.55, PARTIAL 0.25, FOLLOWS 0.20.

## Reported without a rule

- Flip rate and closure for every reader, prompt type and band. EARLY against LATE shows where in depth the exchange has to act.
- The answer exchange beside the intermediate's exchange on EARLY, LATE and WS. The paper reports that the intermediate's swap takes effect earlier in depth than the answer's. Nanda et al. and Zeisler report that answer swaps do at least as well.
- After the EARLY swap, with nothing edited from layer 40 on. At the final prompt position and at the last token of the slot's filler, the two lens coordinates at layers 40, 44, 48, 52, 56 and 59, clean and edited, and the share of items where the alternative's coordinate exceeds the original's. This shows whether what was swapped in stays once the clamp is released.
- Reading 2 by category (countries, cities, persons, elements) and by relation. For each item-relation, the cosine at layer 32 between the swap direction (the lens row of B' minus that of B) and the answer direction (the lens row of the alternative's answer minus that of B's answer). Flip rates for the half with the higher cosine against the half with the lower.
- The answer part and the remainder applied alone, by relation and prompt type, beside the full swap. Tang reports 26%, 12% and 65% (neither alone) of the full swap's flips on other items and models.
- The lettered choice on Named against Described.
- The logit-lens exchange.
- Edit norm over activation norm by arm, layer and prompt type, and the number of edited positions per prompt type.
- The list of kept item-relations per reading and why each dropped one was dropped.

## Budget

One smoke call and one production call. Worst case 5.00 dollars for the run.
