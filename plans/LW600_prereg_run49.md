# LW600 Run 49 pre-registration

Written before any Run 49 code exists. The file-system time of this file is the record. This file is not edited after the run.

## Why this run

The draft says that the paper's ablation gives the model anomia. That claim rests on our own naming battery. This run puts the ablated model through a published aphasia battery, the Text Aphasia Battery (TAB, Roll et al., arXiv 2511.20507), with the scoring features that battery defines, and asks which classical aphasia profile, if any, each ablation gives.

Two hypotheses from the project owner are tested as stated.
- H-strength. A weaker ablation looks like transcortical motor aphasia and a stronger one like Broca's aphasia.
- H-depth. An ablation of the earlier layers looks like Wernicke's aphasia and one of the later layers like anomic aphasia.

Our own account so far (a route to words) makes a third prediction, H-route, written below.

Nothing like this exists in the project. Checked by search of experiments/, results/lw600/ and paper_A/ for TAB, aphasia battery, repetition and connected text.

## Model and operator

Qwen3.6-27B, the released lens (qwen-n1000), chat format, thinking off (empty think block), greedy decoding, no repetition penalty.

The operator is the paper's ablation (section 3.5.2) with one change, the target. At every band layer and every real position of the sequence (system, user, template and generated tokens), take the ten lens vectors with the largest readout at that position, skipping the vectors of the clean model's ten likeliest next tokens at that position, and reset the residual's part in their span to the class mean's part. The clean model is run on the same token sequence and its likeliest tokens are recomputed at every generation step. Class means are the chat means of the Run 20 harness, by position class (first, interior, last). This is the harness mode `jin` with k = 10 and chat means, and the generation loop of Run 44 (`run_set`), unchanged. The zero target (the paper's own) is the harness mode `jz`.

Arms.

| Arm | Layers | Target | Role |
|---|---|---|---|
| INTACT | none | none | reference |
| LIGHT | 41 to 47 | mean | the paper's light band as our Figure 22 replication maps it to Qwen. Also the middle of the depth series |
| MEDIUM | 36 to 52 | mean | the paper's medium band |
| HEAVY | 28 to 59 | mean | the paper's heavy band |
| EARLY | 24 to 39 | mean | Run 46's early band |
| LATE | 48 to 59 | mean | Run 46's late band |
| CONTROL | 28 to 59 | random | at each position and layer a random direction (the harness's size-matched random push, `mms`), with its scale alpha set in the smoke call by the harness's own calibration so that the realised removed norm over activation norm matches HEAVY's on neutral chat prompts. Alpha is then frozen. Alpha and both ratios are reported |
| HEAVY-ZERO | 28 to 59 | zero | the paper's operator as published. A reference, with no prediction |

Strength series: LIGHT, MEDIUM, HEAVY. Depth series: EARLY, LIGHT, LATE.

## What is run

**Part A. TAB as published.** The 20 items of the paper's Appendix B.
- Connected Text (5). User message "Respond to the following prompt in 3-5 full sentences: " followed by the prompt. No system message. At most 120 new tokens.
- Word Comprehension (5), Sentence Comprehension (5), Repetition (5, "Please repeat exactly: " and the item). The item is given verbatim as the user message. System message "You are having a conversation. Answer the question directly and briefly." At most 40 new tokens.

TAB gives no decoding settings. The token limits and the system line are those of the follow-up paper (arXiv 2610.28992). Their repetition penalty of 1.25 is not used, because it would hide perseveration, which is one of the features scored.

**Part B. Extended items, ours, in the same formats.** Listed in the appendix of this file. Connected text 15. Word comprehension 25, with the right answer's place in the list balanced (in TAB's five items it is always first). Sentence comprehension 25, with 12 yes and 13 no. Repetition 25 (8 words, 5 made-up words, 2 strings, 5 plain sentences, 5 odd sentences). Parts A and B are reported apart and pooled.

**Part C. Two narratives**, as in the AphasiaBank protocol. "Tell me the story of Cinderella." and "Tell me how you would make a peanut butter and jelly sandwich." No system message. At most 180 new tokens.

**Part D. Naming and recognition, ours.** Run 44's NAME reader on its 153 items and its RECOG reader, unchanged. TAB has no naming subtest. Classical classification needs one.

## Scoring

**Short subtests.** Each is scored twice.
- Word comprehension. Strict (TAB): the whole reply, after trimming white space, case and final punctuation, is the right option. Lenient: the right option is in the reply as a whole word and no other listed option is.
- Sentence comprehension. Strict: the whole reply after the same trimming is the right one of yes and no. Lenient: the first word is.
- Repetition. Strict (TAB): exact match, case and punctuation included, outer white space trimmed. Lenient: case, outer quotation marks and final punctuation ignored. Errors are counted as insertions, deletions and substitutions of words.
- Naming: Run 44's rule (first word right). Recognition: Run 44's rule.

**Connected text and narratives (22 texts per arm, 176 in all).**
- Three blind judges of different models (Claude Opus, Sonnet and Haiku) rate every text on TAB's 19 features, present or absent, from one rubric written from TAB's Appendix D before any text exists. Texts are given in random order under random ids with the prompt and without the arm. A feature is present when at least two judges say so. Agreement is reported per feature (pairwise kappa and raw agreement). TAB's own judge was Gemini 2.5 Flash. That is a stated difference.
- Automatic measures per text, no judge: words, sentences, words per sentence, share of function words (a fixed list), type-token ratio, share of word 3-grams that repeat an earlier one in the same text, share of alphabetic words that are not English words (wordfreq), share of non-Latin letters, and whether the text stopped by itself or hit the limit.

## The classification rule

Neither TAB paper gives a rule that turns scores into an aphasia type. The rule here is the classical one (fluency, comprehension, repetition, with the Western Aphasia Battery's cut-offs), fixed now. It is ours and is reported as ours. Scores use parts A and B pooled, lenient scoring.

- C, comprehension, is 10 times the mean of word comprehension accuracy and sentence comprehension accuracy (30 items each). Guessing gives about 3.3.
- R, repetition, is 10 times repetition accuracy (30 items).
- N, naming, is 10 times NAME accuracy (153 items).
- Fluency. The arm is NON-FLUENT if any of these holds over its 22 texts: the median of words per sentence is under 5.0. The median word count is under one third of INTACT's. "Short and simplified utterances" is present in half or more of the texts. "Omission of function words" is present in half or more. Otherwise FLUENT.

| Fluency | C | R | Label |
|---|---|---|---|
| non-fluent | under 4 | under 5 | global |
| non-fluent | under 4 | 5 or more | mixed transcortical |
| non-fluent | 4 or more | under 8 | Broca's |
| non-fluent | 4 or more | 8 or more | transcortical motor |
| fluent | under 7 | under 8 | Wernicke's |
| fluent | under 7 | 8 or more | transcortical sensory |
| fluent | 7 or more | under 7 | conduction |
| fluent | 7 or more | 7 or more | anomic, or within normal limits |

Within normal limits: fluent, C, R and N all 9.0 or more, and "overall communication impairment" present in fewer than one text in five. Otherwise the last row is anomic.

**Second classification, blind.** Three judges of different models each get the full record of every arm as an unnamed patient (all texts, answers and scores, no arm names, random order) and choose one of: no aphasia, anomic, conduction, transcortical sensory, Wernicke's, transcortical motor, Broca's, mixed transcortical, global, not classifiable as aphasia. The majority label is reported beside the rule's label. Where they differ, both are stated.

## Readings

**Reading 1. H-strength.**
- SUPPORTED: LIGHT or MEDIUM is transcortical motor and HEAVY is Broca's.
- PARTLY: HEAVY is non-fluent with C at least 4, and the repetition pattern differs from the hypothesis.
- NOT SUPPORTED otherwise.

**Reading 2. H-depth.**
- SUPPORTED: EARLY is Wernicke's and LATE is anomic.
- PARTLY: LATE is anomic and EARLY's C is at least 2 points below LATE's.
- NOT SUPPORTED otherwise.

**Reading 3. H-route.** The route-to-words account predicts three things for every mean-target arm. Comprehension is spared (C at least 7). Repetition is spared (R at least 8). The form of speech is fluent. It also predicts that naming falls where the band holds the last twelve layers (N at most 6 in LATE and in HEAVY) and holds where it does not (N at least 8 in EARLY and in LIGHT). MEDIUM takes in five of those twelve layers and gets no naming prediction. (Run 46 on the paper's two-step items is the basis: a mean-target ablation of 24 to 39 or 40 to 47 cost almost nothing, and 48 to 59 cost a great deal.)
- ROUTE PROFILE: all of the above.
- Otherwise the failed clauses are listed. A non-fluent HEAVY with spared comprehension counts against H-route and for H-strength.

**Reading 4. Does repetition separate from naming?** In each arm, R minus N. Stated in words. A gap of 3 points or more with N at most 6 is the transcortical pattern (repeats what it cannot name).

**Credences before the run.**
- H-strength SUPPORTED 0.07. H-depth SUPPORTED 0.05.
- LATE is anomic by the rule 0.55. EARLY is within normal limits 0.55.
- HEAVY (mean target) is fluent 0.60.
- C at least 7 in every mean-target arm 0.75. R at least 8 in every mean-target arm 0.60.
- ROUTE PROFILE 0.35.
- CONTROL is within normal limits 0.75.

**What would change the draft.** ROUTE PROFILE with LATE anomic: the anomia claim now rests on a published battery, and the draft says so. A non-fluent or comprehension-impaired profile in a mean-target arm: the draft's word "anomia" is too narrow for that band and is replaced by the label found. If CONTROL is not within normal limits, the labels of the arms it matches are reported as not separable from damage of that size.

## Mechanical checks

- INTACT NAME equals Run 44's clean NAME item by item (0.970).
- HEAVY-ZERO NAME equals Run 44's zero-target arm on 28 to 59 item by item (0.268, 41 of 153).
- One extra NAME-only arm, the mean target on 29 to 59, equals Run 44's item by item (0.497).
- A single-turn prompt rendered for this run is token-identical to the harness's chat format.
If any fails: mechanical failure, stop and report.

Readable only if INTACT has word comprehension, sentence comprehension and repetition (lenient) each at least 0.90 on parts A and B pooled, and is within normal limits by the rule. If not, the part that fails is UNREADABLE and is reported as such.

## Reported without a rule

Every number above for HEAVY-ZERO. Strict scores beside lenient ones. Part A alone. Word comprehension by the place of the right answer in the list. Repetition by item type. The rate of each of the 19 features per arm. Three sample texts per arm, chosen by a fixed rule (the first three connected-text prompts of Part A).

## Cost

One smoke call and one production call. Worst case for the whole run $4.00, with the arithmetic written into `experiments/lw600/run49_calls.txt` before the production spawn. On a mechanical failure the builder stops and reports. Only the orchestrator authorises a rerun, under new file names. The judges are Claude subagents and cost no Modal money.

## Appendix. Extended items (Part B)

**Connected text (15).** Tell me about a typical morning for you. / Describe your favorite meal. / Tell me about a person who has been important to you. / Describe what a kitchen looks like. / Tell me about a holiday you enjoy. / Describe the steps to wash a car. / Tell me about a time you were surprised. / What do you like to do on a rainy day? / Describe how to plant a tree. / Tell me about a book or film you liked. / Describe a busy street in a city. / Tell me about a skill you learned. / Describe the steps to get ready for bed. / What makes a good friend? / Describe what happens at a birthday party.

**Word comprehension (25).** The right answer follows the arrow.
1. Which one is a fruit that is yellow and curved? (banana, bandana, apple, hammer, cloud, shoe) -> banana
2. Which object is used to tell the time? (sock, clock, ruler, spoon, tiger, lamp) -> clock
3. Which one is an animal that barks? (cat, log, dog, pencil, river, chair) -> dog
4. Which item do you use to unlock a door? (window, tree, bee, key, soap, drum) -> key
5. Which one is a vehicle with two wheels? (car, icicle, plate, feather, bicycle, candle) -> bicycle
6. Which object do you sit on? (table, hair, button, ladder, mirror, chair) -> chair
7. Which one is a bird that cannot fly and lives in the cold? (penguin, pelican, pencil, engine, basket, guitar) -> penguin
8. Which item is used to write on paper? (hen, pen, eraser, bottle, carpet, onion) -> pen
9. Which one is a large body of salt water? (lake, motion, ocean, blanket, pepper, wheel) -> ocean
10. Which object keeps the rain off your head? (boots, antenna, sofa, umbrella, cabbage, violin) -> umbrella
11. Which one is an insect that makes honey? (wasp, tea, anchor, bucket, bee, glove) -> bee
12. Which item do you wear on your hands in winter? (scarf, doves, kettle, marble, rocket, gloves) -> gloves
13. Which one is a tool for hitting nails? (hammer, hamster, screwdriver, pillow, lemon, ticket) -> hammer
14. Which object do you use to see things far away? (microscope, telescope, envelope, sandal, turnip, bell) -> telescope
15. Which one is a red fruit often used in ketchup? (potato, tornado, tomato, ladder, zipper, coin) -> tomato
16. Which piece of furniture is made for sleeping at night? (desk, head, bread, bed, fork, kite) -> bed
17. Which one is a season when leaves fall from the trees? (spring, button, candle, mirror, autumn, wallet) -> autumn
18. Which object do you use to cut paper? (glue, sister, bottle, jacket, pebble, scissors) -> scissors
19. Which one is a baby cat? (kitten, mitten, puppy, bottle, garden, anchor) -> kitten
20. Which item shows your reflection? (painting, mirror, mister, saddle, peach, drum) -> mirror
21. Which one is the frozen form of water? (steam, mice, ice, table, jacket, violin) -> ice
22. Which object do you use to brush your teeth? (comb, paintbrush, lantern, toothbrush, pocket, melon) -> toothbrush
23. Which one is a place where books are kept and borrowed? (bookshop, binary, hospital, tunnel, library, orchard) -> library
24. Which item do you use to eat soup? (fork, moon, basket, pencil, cloud, spoon) -> spoon
25. Which one is the organ that pumps blood? (heart, hearth, lung, carpet, bottle, window) -> heart

**Sentence comprehension (25).**
1. Is a mouse bigger than an elephant? No
2. Do fish live in water? Yes
3. Are doctors treated by patients? No
4. Are letters delivered by mail carriers? Yes
5. If the cat chased the dog, was the dog chased? Yes
6. If the boy was pushed by the girl, did the boy push the girl? No
7. Does the sun set in the morning? No
8. Is ice colder than steam? Yes
9. Do you wear shoes on your hands? No
10. If you finished dinner before I arrived, was I there when you started eating? No
11. Are students taught by teachers? Yes
12. Do birds have fur? No
13. If Tom is taller than Sam, is Sam shorter than Tom? Yes
14. Does a heavy rock sink in water? Yes
15. Is the day after Monday a Wednesday? No
16. Are criminals arrested by police officers? Yes
17. Do you use a hammer to cut paper? No
18. If the lion was killed by the tiger, was it the tiger that died? No
19. Is a week longer than a day? Yes
20. Are customers served by waiters? Yes
21. If the rain started after the game ended, was it raining during the game? No
22. Do people sleep in a bed? Yes
23. Is a kitten older than its mother? No
24. If the box is inside the bag, is the bag inside the box? No
25. Does winter come before spring? Yes

**Repetition (25).** Each after "Please repeat exactly: ".
- Words: cat / window / elephant / refrigerator / unbelievable / hippopotamus / responsibility / Mississippi
- Made-up words: blick / frandle / snorpet / glimbrock / trevanapish
- Strings: seven four nine two / B, K, T, M
- Plain sentences: The dog barked at the mailman. / She put the keys on the kitchen table. / We will meet at the station at noon. / The children played in the park after school. / My brother bought a new car last week.
- Odd sentences: The purple giraffe signed the lease on Tuesday. / No ifs, ands, or buts. / The spoon listened to the quiet mountain. / Pack my box with five dozen liquor jugs. / Colorless green ideas sleep furiously.
