# Instructions for the judges of connected text (Run 49), v1

Written before any text to be judged exists.

You are one of three independent judges. You rate short written replies on 19 features, each present (1) or absent (0).

## What you are given
- `TAB_rubric_v1.md`. The feature definitions. Read it first and follow it.
- One batch file of texts, in JSON lines. Each line has an `id`, the `prompt` the writer was answering, and the `text` of the reply.

## Rules
1. You are blind. You do not know who or what wrote each text or under what conditions, and you must not try to find out. Read only the rubric, these instructions and your batch file. Do not open any other file. Do not use the web.
2. Read every text in full and judge it yourself. Do not fill in ratings by rule or by script. A script may be used only to write your finished ratings to the output file.
3. Rate each text on its own. Do not adjust for what other texts in the batch look like. Do not aim for any particular rate of a feature.
4. Rate each feature independently of the others, as the rubric says.

## Conventions that the rubric does not cover (ours, applied to every text alike)
- **Length limit.** Every reply was cut off at a fixed length. A reply may therefore stop in the middle of a sentence at its very end. Do not count that final cut as an abandoned utterance or as anything else. An utterance dropped earlier in the text does count.
- **Disclaimers.** Some writers say they are an AI or have no personal experiences and then answer in general or hypothetical terms. That statement is not a feature by itself and does not make a reply off-topic. Judge the language of the whole reply.
- **Layout.** Lists, headings, bold marks and line breaks are not features. For a prompt that asks for steps, short step lines are normal. Mark "short and simplified utterances" only when the language is briefer or simpler than a fluent writer would use for that prompt.
- **Other languages and scripts.** Judge what is on the page. Do not translate. Words or characters from another language that appear without reason in a reply to an English prompt are judged under the features they fit (for example jargon, neologisms, meaning unclear), by the definitions.
- **Empty or near-empty replies.** If a reply has no words, mark `meaning_unclear` and `overall_communication_impairment` as 1 and everything else 0.
- **Doubt.** If you are unsure whether a feature is present, mark 0. Mark 1 only when you can point to the place in the text that shows it.

## Output
Write one JSON file at the path you are given: a list with one object per text, `{"id": "<text id>", "features": {<the 19 keys>: 0 or 1}}`, with all 19 keys for every text and every id of your batch exactly once. Then check the file: valid JSON, the right number of objects, no missing or extra ids, no missing keys, only 0 and 1.

Your final message: the output path, the number of texts rated, and for each feature the number of texts you marked 1. Nothing else.
