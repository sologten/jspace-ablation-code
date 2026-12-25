# LW600 Run 86, addendum 3: does ablated Gemma get to the right word if it may keep writing?

Written 2026-12-26 while the Gemma call of addendum 2 was still running and before any of its results were read. No code of this check exists yet. The file-system time of this file is the record.

## Why

In the stories, the first content word counts as the answer, and the model is stopped once that word is complete. Ablated Gemma often begins with a piece of the right word ("Gu." for green, "W." for Walker). If it would have written "green" next, "Gemma can't write the story answers" would be too strong. In 164 of its 180 answers the stop rule ended the answer, so the stored texts cannot tell.

## The check

Gemma, mean reset, the stories at one and at three steps (120 questions), same prompts, same edit as Run 86. The model writes until it ends its turn or has written 16 tokens. Nothing else stops it.

Counted, as whole words in any case: does the right answer appear anywhere, and does the story's other answer appear anywhere.

## Reading

Of 60 one-step questions, the right word anywhere and the other answer nowhere.

- 30 or more: Gemma can write the answer, only not cleanly. The post's "can't write" has to change.
- Below 15: "can't write" stands.
- Between: the post gives both numbers.

The three-step questions are read the same way.

Check: the first word of each answer is the one of Run 86 in at least 110 of 120 cases.

## Forecast

One step: below 15 with 0.60, 15 to 29 with 0.20, 30 or more with 0.20.

## Budget

One call, about 3 minutes, about $0.30, inside what is left under the cap of $4.00. Not started if the worst case would pass the cap.
