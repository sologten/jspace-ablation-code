# Code and results for the J-space ablation post

Plans, scripts, item files and results for the runs named in the post ([link]). The post's appendices are in [`APPENDICES.md`](APPENDICES.md), and a longer version of the post is in [`LONG_VERSION.md`](LONG_VERSION.md). Section numbers here and in the appendices refer to the long version.

Models: Qwen3.6-27B and Gemma-3-27B-IT, with the public J-lenses hosted by Neuronpedia.

## Layout

| Folder | What is in it |
|---|---|
| `plans/` | The plan written before a planned run, with its addenda and errata. |
| `experiments/lw600/` | Scripts. A run's own files start with `runNN_`. The remaining files are modules that those scripts import or load. |
| `experiments/lw600/data/` | Item files written for this project. |
| `results/lw600/` | Results. `runNN_summary.txt` is the readable summary. `runNN_parts/` holds the raw outputs that do not print other people's prompts. |
| `paper_A/jabl/` | Six result files of the earlier ablation battery (the daggered tasks of Figure 1 and the sentiment row of Appendix A) and the scripts that wrote them. |
| `figures/` | `lw600_fig1_v68.png` is Figure 1 of the appendices, `lw600_fig1_v70.png` is the figure in the post. |

## Where each run is

Scripts are in `experiments/lw600/`, results in `results/lw600/`, plans in `plans/`.

| Run | In the long version and appendices | What it is | Main scripts | Summary |
|---|---|---|---|---|
| 16 | Section 4, Appendices A and C | Multi-step arithmetic | `run16_mhanomia.py`, `run16_analyze.py` | `run16_run_summary.txt` |
| 20 | Appendices C and D | Logit-lens comparison and the property test | `run20_chatmu.py`, `run20_analyze.py` | `run20_summary.txt` |
| 21 | Section 4, Appendix C | Story chains at one, two and three steps | `run21_chain.py`, `run21_analyze.py` | `run21_summary.txt` |
| 43, 45, 47 | Appendix E | Swaps on the 77 described entities | `run43_probe.py`, `run45_probe.py`, `run47_probe.py` and their `_analyze.py` | `run43_summary.txt`, `run45_summary.txt`, `run47_summary.txt` |
| 44 | Figure 1, Appendix B | Names, including verification and writing a listed name | `run44_probe.py`, `run44_analyze.py` | `run44_summary.txt` |
| 49 | Section 3, Appendices C and D | Naming battery and aphasia battery | `run49_probe.py`, `run49_analyze.py`, `run49_gemini_judge_v2.py` | `run49_summary.txt`, ratings in `run49_judge/` |
| 52c | Figure 1, Appendices B and C | One- and two-step facts and the middle entity | `run52c_probe.py`, `run52c_analyze.py` | `run52c_summary.txt` |
| 53 | Section 3, Appendix C | Two-step test, written against picked: the plan and its first build | `run53_probe.py`, `run53_foilprep.py`, `run53_analyze.py` | `run53_smoke_summary.txt` (test call only) |
| 53c | Section 3, Appendix C | The two-step test as run | `run53c_probe.py`, `run53c_analyze.py` | `run53c_summary.txt` |
| 53d | Section 3, Appendix C | Further analysis of Run 53c | `run53d_analyze.py` | `run53d_summary.txt` |
| 54 | Appendix D | Random damage matched on naming loss | `run54_probe.py`, `run54_analyze.py` | `run54_summary_final.txt`, ratings in `run54_judge/` |
| 55 | Figure 1, Appendix B | Property judgments and first letters | `run55_probe.py`, `run55_analyze.py` | `run55_summary.txt` |
| 57b | Section 3, Appendix C | Harder pairs (born and died) | `run57b_probe.py`, `run57b_analyze.py` | `run57b_summary.txt` |
| 58, 58b | Appendix B | J++ lens, first comparisons | `run58_probe.py`, `run58b_probe.py` and their `_analyze.py` | `run58_run_summary.txt`, `run58b_run_summary.txt` |
| 59 | Appendices B to D | J++ lens on the 43 tasks | `run59_tasks_a_probe.py`, `run59_tasks_b_probe.py`, `run59_ctrl_probe.py`, `run59_pairs_probe.py`, `run59_43tasks_analyze.py` | `run59_summary.txt` |
| 61 | Section 3, Appendix C | Harder pairs with both countries stated in the prompt | `run61_bd_swap.py`, `run61_stories_probe.py`, `run61_stories_analyze.py` | `run61/`, `run61_stories/` |
| 62c | Section 4, Appendix E | Story chains, swap of the middle step | `run62c_clamped_swap.py` | `run62/run62c_clamped_swap.json` |
| 62d | Appendix E | Story chains, reading the middle step with the J-lens | `run62d_ic_vs_param.py` | `run62/run62d_ic_vs_param.json` |
| 62i | Appendix E | The 68 prompt pairs: swap, steering and transplant | `run62i_fact.py`, `run62i_fact_analysis.py` | `run62i/summary.json` |
| 79 | Opening, Section 4, Appendix C | The paper's zero reset on the story chains and the multi-step arithmetic | `run79_zero_incontext.py`, `run79_analyze.py` | `run79_summary.txt` |
| 86 | Opening, Sections 4 and 5, Appendix C | Math word problems answered without written steps, and the stories and sums on Gemma | `run86_word_problems.py`, `run86_analyze.py`, `run86_lean.py` | `run86_summary.txt`, `run86_lean.txt` |
| 86b | Appendix C | Sums whose every step is one digit, on Qwen | `run86b_digit_sums.py`, `run86b_analyze.py` | `run86b_summary.txt` |
| 86c, 86d | Section 4, Appendix C | Why Gemma can't write the story answers: ordinary text, weaker resets, other averages, longer answers | `run86c_partial.py`, `run86c_analyze.py`, `run86d_long.py`, `run86_mistakes.py` | `run86c_summary.txt`, `run86d_summary.txt`, `run86_mistakes.txt` |
| `dd26survival` | Section 4, Appendix C | Whether the ablation reaches the step before the answer in a story, and what happens when that word is reset too, on Qwen | `causal.py` and the other scripts in `results/lw600/dd26survival/`, `survival_counts.py` | `survival_counts.txt` |

Plans exist for Runs 43, 44, 45, 47, 49, 53, 54, 55, 57b, 58, 79 and 86. The plans of Runs 86b, 86c and 86d are addenda 1, 2 and 3 to the plan of Run 86. The plans of `dd26survival` are `Protocol.md` and `Causal-lock.md` in its folder.

## Other sources of Figure 1 and Appendix B

- The table of all 43 tasks under both lenses is section 2 of `results/lw600/run59_summary.txt`.
- Free-text tasks: `results/lw600/run6_summary.txt`, written by `analyze_experience.py`.
- Comparison of two named things: `run14b_*`.
- Matrix puzzle: `run50b_*`.
- Earlier battery: `paper_A/jabl/results/ablation_methods_qwen27_jlens.json` and `ablation_methods_gemma27_jlens.json`.

## Running the scripts

The scripts run on Modal with an H100 GPU, except those of `dd26survival`, which ran on Google Colab CPUs. They install the lens code from `github.com/anthropics/jacobian-lens` and load the lenses from `neuronpedia/jacobian-lens` on Hugging Face. A Hugging Face token is read from a Modal secret named `huggingface-secret`. Where a run has a `runNN_calls.txt`, it records the commands of that run.

Nothing was rerun from this copy except the analysis of Runs 86 to 86d, which gave the same summaries. Most scripts do not run from it as it stands. Many import the harness package `jsp` from `references/jspace-preference-v1/src/`, which is not here. Many read an item file that is left out, and `REPO_NOTES.md` lists which.

## Not here

- The script that drew Figure 1.
- Every file that repeats text written by other people: the paper's prompts and rubrics, the Text Aphasia Battery's items, rating prompt and rubric, the matrix puzzles, and the item files and raw outputs that print them. In six readable summaries only the quoting lines are cut, and in 16 result files one sample prompt.
- The picture-naming runs (Run 51) and the files that quote their test words.
- The texts of the GSM8K problems and of the ordinary texts in Run 86. Its result files give each one's position in its source.
- The follow-up tests of `dd26survival`, which the post doesn't use, and its raw archives. `survival_per_prompt.json` holds what the counts in Appendix C need.
- Logs, tensors and working notes.

`THIRD_PARTY.md` says what the scripts use of other people's work, what is left out and by which rule. `REPO_NOTES.md` lists every file left out.
