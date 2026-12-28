# Other people's work: what the scripts use and what is left out

Apart from two example prompts in `LONG_VERSION.md`, no file in this copy repeats text written by other people. The rule, and the few short quotations that remain, are at the end.

## Used at run time, not copied here
- **Lens code.** `github.com/anthropics/jacobian-lens`, installed inside the container.
- **J-lenses.** The public lenses hosted by Neuronpedia (`neuronpedia/jacobian-lens` on Hugging Face) for Qwen3.6-27B and Gemma-3-27B-IT, and the J++ lens for Qwen3.6-27B from the same place.
- **Model weights.** Qwen3.6-27B and Gemma-3-27B-IT. Model outputs are in the result files.
- **The paper's prompt files.** `lens-eval-multihop.json` and `probe-swap.json`, released with Gurnee et al. (2026). The scripts expect them at `references/jspace-preference-v1/src/jsp/data/`.
- **Text Aphasia Battery** (Roll et al., arXiv 2511.20507). The 20 items of its Appendix B, and the rating prompt and definitions of its Appendix D.
- **NeuroCognition suite** (Haznitrama et al., arXiv 2603.02540), code at `github.com/reggans/CognitiveEval`. The matrix-puzzle script `run50_probe.py` expects it at `references/cognitiveeval_deb6ff9/repo`.
- **wordfreq**, for word frequencies.
- **The prompts behind the averages.** The mean reset needs average activations. Many runs take them from 300 prompts of a pool (`taskpool.json`) built from the splits of `github.com/oscar-gilg/probing-persona-preferences`, which gather prompts from WildChat, Alpaca, MATH, BailBench and a stress-test set. Run 86 also uses 150 other texts of this pool as ordinary text. The run in `dd26survival` takes its 300 from the same pool.
- **GSM8K** (Cobbe et al., arXiv 2110.14168). Run 86 asks 300 of its 1,319 test problems, read inside the container.

## Left out because the file repeats their text
`REPO_NOTES.md` lists every file.
- **The paper's prompts.** The item files built from them (`run16_items_v1.json`, `run22_items_v1.json`, `run52b_forms_v2.json`, `run53_foils_v1.json`, `run53_foils_checked_v1.json`), the script that builds the first of these (`run16_build_items.py`), and the raw outputs that print a prompt beside its answer.
- **The paper's text.** Its three grading rubrics for the free-text tasks (`experience_prompts_v1.json`) and one example passage (`run12a_items_v1.json`), with the outputs that quote them.
- **Text Aphasia Battery.** The item file of Run 49 (`run49_items_v1.json`), which holds the battery's 20 items beside the items written for this project. Also `run54_refs_v1.json`, `run49_cputest.py`, the rating prompt and rubric (`results/lw600/run49_judge/TAB_*`), the texts handed to the judges, and the raw outputs and JSON summaries of Runs 49 and 54 that print the items.
- **NeuroCognition suite.** The puzzles it generated for the matrix task (`run50_rapm_items_v1.json`) and the outputs that print them.
- **wordfreq.** A table of word frequencies (`run15_name_words_zipf.json`).
- **Philadelphia Naming Test** (Moss Rehabilitation Research Institute). Everything from the picture-naming runs is left out: the word list (`experiments/lw600/data/run51_items_v1.json`), the scripts of Run 51, its results, and the raw outputs of those tasks in Run 59 (`results/lw600/run59_parts/run51_v3_run_qwen27.json`). `run59_43tasks_analyze.py` imports `run51_analyze`, so it does not run as it stands. The scores of these tasks are in `results/lw600/run59_summary.txt`.

## Also left out
- **Logs, tensors, one plot and one file of working notes.** Listed in `REPO_NOTES.md`.
- **Earlier versions of the Run 53 scripts** (`experiments/lw600/run53_build/`).

## What remains that refers to their work
- **Names used as labels.** The paper's item names (such as `carnival-ocean`) and the battery's item ids (such as `conn_A01`) identify rows in the results. The names of the battery's 19 rating features are the keys of the judges' ratings.
- **Answers.** One- or two-word answers and swap targets from the paper's files (such as "Atlantic") appear in scores and outputs.
- **Model outputs for left-out prompts**, in files that give the item name and not the prompt.
- **GSM8K's numbers.** For each of the 300 problems, `run86_parts/` gives its position in the test set, the right answer, and the number and results of its steps.
- **The paper's prompt format.** Items written for this project use it ("Fact: The capital of the country where ... is").
- **Two of the paper's prompts, quoted as examples.** `LONG_VERSION.md` gives one in its first table (the Amazon River) and one in Section 3 (the country where Polish is spoken). It also quotes five words of the paper's text.
- **Short quotations, each under 12 words.** Four scripts (`run20c_chatmu.py`, `run24_naming.py`, `run25_naming.py`, `run44_probe.py`) quote part of one of the paper's prompts in a comment, as an example. `run50_probe.py`, `run50b_probe.py`, `run50_cputest.py` and `run50b_cputest.py` repeat a two-line answer instruction of the suite. The plan of Run 49 quotes the battery's two prompt prefixes and one system line of its follow-up paper (arXiv 2610.28992), and `PATIENT_INSTRUCTIONS_v1.md` in `run49_judge/` quotes one of the prefixes. The first addendum of Run 86's plan gives one of the paper's sums as an example.
- **A list of four cards.** A mock turn in `run50_probe.py` and `run50b_probe.py` lists the same four cards as one of the suite's test files.

## Changed in this copy
- A home-folder path of the machine the work was done on was replaced by `/Users/USER` in the files listed in `REPO_NOTES.md`. The plans were not touched.
- In the readable summaries listed in `REPO_NOTES.md`, each line that quotes one of the paper's prompts or one of the battery's items was replaced by a line that says so.
- 16 result files, also listed there, kept the end of one of the prompts behind the averages as a sample (field `chat_example`). The field now says that it was left out.

## The rule
A file counts as repeating other people's text when it holds
- one of the paper's prompts or one of the battery's items with at least 80% of its words in one unbroken run, or
- an unbroken run of 12 or more words from any of the texts above, the paper itself included, or
- one of the random strings of the suite's puzzles.

The prompts behind the averages count only by the second point, because many of them are common questions. So does GSM8K, whose problems and solutions are checked through fingerprints of every 12 words in a row.

The rule is applied when this copy is built, and the finished copy is checked against it again. The two example prompts in `LONG_VERSION.md` are the only exception.
