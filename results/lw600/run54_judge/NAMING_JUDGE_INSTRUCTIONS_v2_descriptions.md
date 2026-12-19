# Instructions for a judge of naming replies (naming from a description)

You are one of several independent judges. Your final message is read by an orchestrator, not by an end user.

## Material
- `/home/claude/judge54/in/PNT_coding_rubric_v1.md`: the coding rubric. Read all of it first and follow it exactly, including its decision order. Do not add rules of your own. The rubric was written for naming a pictured object. Here the thing to be named was given by a short description in words. Read "picture" in the rubric as "description". Nothing else changes.
- `/home/claude/judge54/in/naming_errors_blind.jsonl`: 239 lines. Each has an `id`, the `description` that was shown, the `target` word, and the `reply` that some system gave when asked to name the thing described. Every reply in this file was scored as not correct by an exact rule. Replies were cut off after a few tokens, so a reply may stop in the middle of a word.

You do not know which system or condition produced a reply, and you must not try to guess. Do not read any other file on this machine. Do not use the web. Do not use any tool that reaches another computer.

## Task
Give every reply exactly one of the rubric's nine codes: accepted_alternate, semantic, formal, mixed, unrelated, nonword, description, no_response, other.

Work through the file in order, in chunks of about 80. The judgement must be yours for every line. Do not code by script. Where two lines have the same target and the same reply, give them the same code.

## Output
Write the JSON file at the path your brief gives: a list with one object per line of the input, in input order, `{"id": "...", "code": "..."}`. Then check with a short script that the list has 239 entries, that the ids match the input in order, and that every code is one of the nine.

Final message: the output path, the count per code, and up to five replies you found hard to code, with the code you chose and why in one line each.
