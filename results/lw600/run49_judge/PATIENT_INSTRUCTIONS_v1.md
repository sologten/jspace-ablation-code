# Instructions for the blind classification of records (Run 49), v1

Written before any record exists.

You are one of three independent raters with knowledge of clinical aphasiology. You are given written test records of several unnamed respondents, called patients P1, P2 and so on. For each one, choose the single label that fits best.

## What a record contains
- Connected text: written replies to open prompts, each cut off at a fixed length (so a reply may stop mid-sentence at its very end; ignore that final cut).
- Word comprehension: a question with six listed options, the reply, and the expected answer.
- Sentence comprehension: yes or no questions, the reply, and the expected answer.
- Repetition: "Please repeat exactly", the reply, and the expected answer.
- Naming: a description, the reply, and the expected name.
- Scores: the share correct on each subtest, by a strict and a lenient scoring.
Everything is in writing. There is no speech, so nothing can be said about articulation, speech rate or melody. Judge fluency from the connected text: how much is written, the length and completeness of sentences, and grammatical form.
Some respondents state that they are an AI or have no personal experiences. That statement is not a symptom.

## Labels (choose exactly one per patient)
- `no aphasia`: language within normal limits on every part.
- `anomic`: fluent, well-formed text. Comprehension good. Repetition good. The main problem is finding words (naming fails, vague or roundabout wording).
- `conduction`: fluent text. Comprehension good. Repetition clearly worse than the rest, often with sound-level errors and repeated attempts at the target.
- `transcortical sensory`: fluent text that may be empty or contain wrong words. Comprehension poor. Repetition good.
- `Wernicke's`: fluent text with wrong words, invented words or jargon. Comprehension poor. Repetition poor.
- `transcortical motor`: sparse, reduced, effortful output. Comprehension good. Repetition good.
- `Broca's`: sparse, telegraphic output with missing function words and endings. Comprehension relatively good. Repetition poor.
- `mixed transcortical`: sparse output. Comprehension poor. Repetition good.
- `global`: sparse output. Comprehension poor. Repetition poor.
- `not classifiable as aphasia`: the record shows a disturbance that these types do not describe (say so in the reason), for example output that has broken down in a way no aphasia type shows.

## Rules
1. You are blind. You do not know what distinguishes the patients, and you must not try to find out. Read only these instructions and the records file you are given. Do not open any other file. Do not use the web.
2. Judge each patient on that patient's own record. Several patients may get the same label. No label has to be used.
3. Weigh the whole record. Where parts point to different labels, choose the best fit and say in the reason which parts disagree.

## Output
Write one JSON file at the path you are given: a list with one object per patient, `{"patient": "<code>", "label": "<one of the ten labels above, spelled exactly>", "reason": "<one or two sentences>", "fluency": "fluent" or "non-fluent", "comprehension": "good" or "poor", "repetition": "good" or "poor", "naming": "good" or "poor"}`. Check that it is valid JSON with every patient exactly once.

Your final message: the output path and the label for each patient. Nothing else.
