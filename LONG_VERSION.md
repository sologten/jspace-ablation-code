# Without its “global workspace”, Qwen blanks on facts but doesn't lose the plot

*This is the long version of the post linked in the [README](README.md). Section numbers in the [appendices](APPENDICES.md) refer to it.*

**TL;DR:** Anthropic's "global workspace" paper ([Gurnee et al. 2026](https://transformer-circuits.pub/2026/workspace/index.html)) argues that a language model needs its J-space, a small set of "J-vectors" corresponding to specific tokens, for multi-step reasoning but [not for recalling simple facts](https://www.anthropic.com/research/global-workspace). I observe something different in Qwen3.6-27B. When I delete (ablate) the J-space, the model gets a third of simple facts wrong (48/72 right, when the intact model gets 70/72). But it can still answer three-step questions when the facts are in the prompt (55/60, intact 58/60). It could be that chaining facts from the prompt is automatic and doesn't need a workspace. But I think this Qwen result warrants a small update downwards for the importance of the J-space in multi-step reasoning for LLMs.

This can be important for safety audits. The paper proposes using J-space readouts in audits to reveal reasoning that a model doesn't write. The paper already shows how J-readouts can miss simpler "automatic" computations which don't use the J-space. But if some of a model's multi-step reasoning works without the J-space, these internal steps could also be missed by the audit.

The paper's authors test multi-step reasoning with two-step questions that need facts from the model's memory. When the model fails to answer these questions, this failure does not distinguish between whether the model failed reasoning, or if it failed recall, or some combination of both. So I also asked questions whose facts are all given in the prompt. The table below shows the model's performance for both types of questions before and after ablations. "Ablated" in the table refers to the milder ablation that I use for most of this post while "zero reset" is the version the authors use in the paper (Section 1). For the random control, I subtract a random vector from the activations at each token and layer, controlling for the same norm as the ablated J-vectors there.

| Qwen's right answers                                                                                                                                                                                      | Questions | Before | Ablated | Zero reset | Random control |
| --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------: | -----: | ------: | ---------: | -------------: |
| **Facts from memory**                                                                                                                                                                                     |           |        |         |            |                |
| One step: "The language spoken in Brazil is"                                                                                                                                                              |        72 |    97% | **67%** |        22% |            93% |
| Two steps: "The language spoken in the country where the Amazon River ends is"                                                                                                                            |       107 |    98% | **48%** |        14% |            93% |
| **Facts in the prompt**                                                                                                                                                                                   |           |        |         |            |                |
| Three steps, in a shuffled story: "The stamp is in the cabinet. The cabinet is in the bathroom. The bathroom is in the pink house. [Three more facts, about another house.] Which house is the stamp in?" |        60 |    97% | **92%** |        95% |            98% |
| Sums like (a + b) × c + d                                                                                                                                                                                 |        40 |   100% | **95%** |        95% |            95% |
| Math word problems (GSM8K), answered with just a number                                                                                                                                                   |       300 |    42% | **43%** |        38% |            41% |

*Even in the paper's version of the ablation, the zero reset, Qwen loses at most 5 percentage points in the bottom three rows.*

I also asked the recall questions in multiple choice format (Section 3). On 75 two-step questions, ablated Qwen could write only 38 answers, but for multiple choice it could choose the right option on 72 questions. This suggests that some of the performance loss may be from the model losing the ability to find the word, with the model still being able to reach the answer. But picking may also just be easier for a damaged model.

Reasons I could be wrong:
- Following facts in the prompt is "automatic" too
- On tasks needing recall, ablated Qwen loses more two-step facts than one-step facts like the paper predicts
- In the paper, the ablation worsens the model's performance on GSM8K problems without CoT, even though their facts are in the prompt. I didn't observe this for Qwen (last row of the table).
- A second model, Gemma-3-27B, can't write the shuffled story answers even at one step. That might just be because the ablation breaks writing in general. When it picks an answer instead, it gets all 60 one-step questions right but drops from 54 to 31 of 60 at three steps, mostly because it answers A even when B is right (Section 4).
- With [a newer way to find the J-space](https://www.lesswrong.com/posts/nc9dHfcB22JdMzGbr/j-lens-jacobian-filtering-enables-more-faithful-workspace), ablation hurts Qwen more, though it still gets 50 of the 60 three-step questions right ([Appendix B](https://github.com/sologten/jspace-ablation-code/blob/main/APPENDICES.md#appendix-b)).
- An audit could still see steps that the model doesn't need the J-space for. 

## 1. I mostly use a milder ablation

Gurnee et al. find a direction for every token at each layer (its J-vector). When the direction for “Warsaw” is active, they interpret it as the model having Warsaw in mind, even if the model never writes it. In their broadest test (14 tasks on Sonnet 4.5, Figure 24), they tried deleting the J-space. They did this by zeroing out the ten most active J-vectors at each token, except the J-vectors of the intact model’s ten likeliest next tokens, so that the answer itself isn’t deleted.

But this zeroing heavily impairs the model's capabilities even on simple one-step tasks. It might be because zeroing also removes each direction’s average level, which later layers may use ([Wang et al. 2022](https://arxiv.org/abs/2211.00593)). [Peter Flo](https://github.com/pgrindehollevik-harvard/jspace-validity) also found that J-space ablations disrupted ordinary next-token prediction more than same-size random edits did. So I instead use the mean reset, setting those ten directions to their average over other text and sparing the same tokens. “Ablated” for the rest of the post means the mean reset, and “zero reset” means the paper’s zero reset. I use Qwen3.6-27B and Gemma-3-27B-IT with [Neuronpedia’s public J-lenses](https://huggingface.co/neuronpedia/jacobian-lens), on the paper’s band of layers ([Appendix A](https://github.com/sologten/jspace-ablation-code/blob/main/APPENDICES.md#appendix-a)).

## 2. What falls

Gurnee et al. note that which tasks need the J-space "may not be intuitively obvious". A simpler dividing line is how much the model must recall a specific word, even in one step. In the paper's 14 tasks, MMLU and TriviaQA both test recall of facts, one by letter and one in writing, and only the written one falls.

I ran 43 tasks and grouped them by answer format. Writing a word missing from the prompt and generating free text are hit most severely by the ablation. Numbers are the exception: Qwen can still write them when they aren't in the prompt.

![Free text and words missing from the prompt are hit most severely.](figures/lw600_fig1_v70.png)

*The medians for all 43 tasks are in [Appendix B](https://github.com/sologten/jspace-ablation-code/blob/main/APPENDICES.md#appendix-b). [A bigger figure](https://github.com/sologten/jspace-ablation-code/blob/main/figures/lw600_fig1_v68.png) (Figure 1 in the appendices) shows 20 of the tasks one by one, with the zero reset and random controls.*

## 3. Reasoning or word-finding?

**When the written answer is wrong, did the model reach the answer, but only fail to say it?**

So I turned the recall questions into a multiple choice. If the model only lost the ability to say the word, the model’s capability to pick the right choice should be preserved.

I make two versions of each question, listing the options in either order. A model's answer will only count as correct if the model chooses correctly in both versions.

Tasks include:
- **Naming.** Name "the place where planes take off and land" in one word, or pick "A) airport" over "B) harbor".
- **Two-step questions.** Gurnee et al.'s plain-completion two-step prompts, as in the box below, keeping the 75 that intact Qwen got right in a first, looser test (the full set is in [Appendix B](https://github.com/sologten/jspace-ablation-code/blob/main/APPENDICES.md#appendix-b)).

> **The ablated model cannot write the answer** "Fact: The capital of the country where Polish is the primary language is". The intact model answers Warsaw. The ablated model answers Krakow.
>
> **The ablated model can still pick the answer.** The same sentence followed by "A. Warsaw", "B. Krakow" and "The correct completion is option". The ablated model picks Warsaw in either order.

| Qwen, layers 28–59 of 64         | Intact | Random control | Ablated | Zero reset |
| -------------------------------- | -----: | -------------: | ------: | ---------: |
| Names written (of 153)           |    153 |            153 |  **74** |         41 |
| Names picked (of 153)            |    153 |            153 | **152** |        152 |
| Two-step answers written (of 75) |     75 |             71 |  **38** |          6 |
| Two-step answers picked (of 75)  |     73 |             71 |  **72** |         61 |

**The model can often still choose correctly for answers it can’t write.** On the 75 two-step questions, ablated Qwen can write the correct answers for 38 questions, but picks the correct answer 72 times. So here Qwen may reach the answer and fail to say it. Note that this is still not definite evidence, because damaged models generally do worse on free text generation vs multiple choice ([Wen et al. 2026](https://arxiv.org/abs/2606.17609)). In a separate test, random edits much larger than the ablation also hurt Qwen’s writing far more than its picking ([Appendix C](https://github.com/sologten/jspace-ablation-code/blob/main/APPENDICES.md#appendix-c)), so picking may just be easier. But in Qwen2.5-72B, [O’Neill and Reid (2026)](https://arxiv.org/abs/2612.25419) find that the J-space matters for saying a word more than for storing it: swapping one item for another in the J-space switches none of 256 answers where a story mentions the item, but all 256 just before the answer is written.

**Harder pairs are different.** One question asks for the capital of the country where a person “was born,” and another question for “died,” with the same two options (for Rachmaninoff, Moscow and Washington, D.C.). The model should pick correctly for all four questions (both questions, in both option orders) to count as having answered correctly. Random guessing would be expected to get 6 of 96 pairs. Ablated Qwen gets 6 of the 96 pairs, against 25 for the random control and 40 for intact Qwen.

**But telling the model the fact in the prompt brings most of the pairs back.** Give in the prompt that Rachmaninoff was born in Russia and died in the US, and ablated Qwen will pick correctly. With both countries stated, ablated Qwen gets 86 of the 96 pairs, compared to 96 for the intact model, 94 with the random control and 58 with the zero reset (averaged over both orders of the two facts, [Appendix C](https://github.com/sologten/jspace-ablation-code/blob/main/APPENDICES.md#appendix-c)). So the performance loss is bigger when Qwen has to recall the fact than when the prompt supplies it.

## 4. Multi-step questions, but the facts are found in context

A story states six facts in shuffled order, such as “The cabinet is in the bathroom” and “The bathroom is in the pink house”, then asks “Which house is the cabinet in?” Ablated Qwen still wrote 58 of 60 two-step answers (60 intact) and 55 of 60 three-step answers (58 intact). On multi-hop arithmetic like (a + b) × c + d, where the prompt gives the numbers but not the total, it gets 38 of 40 right (40 intact). On math word problems (GSM8K) answered with just a number, it gets 129 of 300 right (127 intact).

The ablation could simply miss the step before the answer, like “bathroom”. It only resets the ten most active J-vectors at each token, and while Qwen reads the question, “bathroom” only makes the top ten in the last few layers. So on 188 new three-step questions I also reset the J-vectors for that word in every ablated layer. Qwen still got 179 right, against 178 with the ablation alone and 186 intact ([Appendix C](https://github.com/sologten/jspace-ablation-code/blob/main/APPENDICES.md#appendix-c)).

On Gemma, the same ablation breaks writing in general, and I don't know why it hits Gemma so much harder. On ordinary text, Gemma's likeliest next token stays the same only 20% of the time (64% for Qwen). It fails even easy sums like (6 × 7) + 5, with 4 of 40 right (22 with a random control), and its story answers become fragments, such as “Gu” instead of “green”. It gets only 1 of the 60 one-step story answers right (60 intact) and 2 of the 60 three-step ones (55 intact, 52 with a random control).

When it picks between the two possible story answers instead, and has to be right in both orders, it gets all 60 one-step questions, but only 31 of the three-step ones (54 intact, 52 with a random control; guessing would get 15). In 26 of the 29 it misses, it answers A in both orders. If I average its preference over both orders to cancel that lean, it gets 52 of 60 (55 intact, 56 with a random control, [Appendix C](https://github.com/sologten/jspace-ablation-code/blob/main/APPENDICES.md#appendix-c)). [Dawlah et al. (2026)](https://arxiv.org/abs/2611.19176) also see Gemma lose more than Qwen, on a one-step task: zeroing the J-space at one word and one layer makes Gemma worse at telling who did what to whom in a sentence (99% to 74%), but barely affects Qwen (79% to 77%).

## 5. How I update

**Less credence that this ablation selectively targets multi-step reasoning.** One-step recall also falls when the J-space is ablated, and on Qwen *multi-step tasks survive the ablation* when the model can find the facts in context (the stories and sums in Section 4). I think this warrants a small update downwards for the importance of the J-space in multi-step reasoning, at least when the facts are in the prompt. But on Qwen, two-step answers from memory still fall further than one-step answers, which fits the paper’s reading. On Gemma, one-step answers from memory fall further than two-step ones ([bigger figure](https://github.com/sologten/jspace-ablation-code/blob/main/figures/lw600_fig1_v68.png)). With the facts in the prompt, its picks fall at three steps but not at one, mostly from a lean towards answering A (Section 4). In smaller models, [Quispe (2026)](https://github.com/alexanderquispe/jlens-open-models/tree/main/experiments/03_jspace) finds one-step recall falling nearly as far as two-step on Qwen3-8B, while on OLMo-3-7B only two-step falls noticeably (ablating middle layers, without sparing the answer).

The way J-space ablation hits model capabilities looks similar to *anomic aphasia*, a language disorder in humans where people fail to produce a word that is often still recognized (weak evidence, [Appendix D](https://github.com/sologten/jspace-ablation-code/blob/main/APPENDICES.md#appendix-d)).

## 6. Discussion

Lost recall, lost word or lost reasoning can all result in a wrong answer. These confounds show just how careful we need to be when designing tasks for understanding causal mechanisms. [WorkspaceBench](https://www.lesswrong.com/posts/Zeg2JztbdhguL48uH/workspacebench-evaluating-interpretability-methods-for-the) has started the work towards creating comprehensive evaluations for how well a lens like the J-lens can read intermediate steps. The effort towards a causal benchmark should vary the recall demand (facts from memory or in the prompt) and the answer format (writing or picking) independently.

Code: [https://github.com/sologten/jspace-ablation-code](https://github.com/sologten/jspace-ablation-code)

Appendices (with the swap experiments): [https://github.com/sologten/jspace-ablation-code/blob/main/APPENDICES.md](https://github.com/sologten/jspace-ablation-code/blob/main/APPENDICES.md)
