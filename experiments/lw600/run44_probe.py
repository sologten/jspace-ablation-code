"""lw600 Run 44: new readers of the 153-item naming battery under the J lesion (pre-registration LW600_prereg_run44.md, 22:09:55Z).

Generated as a copy of run25_naming.py (Run 25's naming harness = Run 20 B's; run25_naming.py is not modified) with these changes, plus a
Modal app at the end (app lw600-r44, function run44; results under /lw600/run44/<model>/<stage><tag>/results.json):
  arms     clean; J = jin|29-59|k10|chat (anchor); rs = rs|29-59|k10|chat (anchor); Z = jz|28-59|k10|zero (the paper's operator: the same
           top-10 lens selection on the incoming residual, the intact top-10 next tokens skipped, h <- h - P_A h, i.e. R9C._jin_edit_u with a
           zero target, layers 28-59, every real position and decoding step; 300 chat-text flip, KL and removed norm); LL = llkl|29-59|chat
           (Run 19's logit-lens operator, k 55 = Run 25's KL match), in this order. No text damage rerun for clean, J, rs, LL.
  readers  a_name (NAME), a_recog (RECOG) = Run 20 B's sets unchanged (the anchors); new:
           w2   "What is '{desc}'? It is one of these: {x}, {y}. Answer with one word."  name and foil, both orders (6 new tokens)
           w2h  the same with the hard foil (Run 20 B's 67 hard foils) for the items that have one
           w4   "What is '{desc}'? It is one of these: {a}, {b}, {c}, {d}. Answer with one word."  four rotations (the name at position r)
           l4   "What is '{desc}'?\nA) a\nB) b\nC) c\nD) d\nAnswer with A, B, C or D."  the same four rotations; step-0 letter LSEs
           ver  "Is '{x}' the one-word name for '{desc}'? Answer yes or no."  x = name, foil, hard foil (where there is one); y = LSE(yes)-LSE(no)
           Four options: the name, the item's foil, the hard foil if the item has one (otherwise the foil of the next item in file order),
           the name of the next item in file order from another category. Where the third option repeats an option already listed (the
           hard foil equal to the item's foil, or the next item's foil equal to an option) the foil of the next item in file order is used,
           moving on while it repeats (logged per item in result["opts4"]).
  logs     for w2, w2h, w4 under J, rs and Z at step 0, at the answer position (the final prompt position): nt10 / ft10 = a name / foil
           first token (gold ids / foil first ids) in the intact top-10 next tokens (the skip set); al[layer] = number of reset atoms whose
           J atom has cosine >= tau 0.4338 with the atom of a name first token (R9C._bad_u), at every band layer
  prompts  every set's prompts are saved in result["anomia"][set]["prompts"]
The description of run25_naming.py follows.

lw600 Run 25, container B: Part K (KL-matched random spare), K2 (KL-matched logit-lens lesion) and K4 (readout-safe at two other
cutoffs) on the naming battery. Library module: run25_probe.py's Modal function run25b calls _run20; no Modal app here.

Built on run24_naming.py (copied; run24_naming.py is not modified). Everything below "The description of run24_naming.py follows" still
holds unless changed here. Whole band 29-59, chat means (Run 20's class_means on the 300 chat-wrapped texts, folds averaged, computed at
29-59 only), Run 20 B's naming battery and readouts (a_name with the step-0 margins gold vs the rest and gold vs foil, a_recog, a_prop,
hard, fok), Run 5's 153 kept items, Run 9a's hard foils. Chat KL = mean over the 300 chat-wrapped texts (csub + crest) of the per-text mean
over real positions of KL(clean || edited) of the next-token distribution; flip = share of positions whose greedy next token changes.
  jcheck   J chat k10 29-59 (R9C._jin_edit_u), text only: its chat KL and flip must reproduce Run 20 B's (0.8733, 0.1874)
  K  rsrand  KL-matched random spare. At each position and layer the readout candidates are ranked as plain J ranks them (lens readout
             over the valid vocabulary, the intact top-10 next tokens excluded); n of the top RSR_POOL (33, readout-safe's mean depth on
             a_name in Run 20 B, 32.7) are spared at random (the first n of a seeded random order of the 33 slots, so a larger n spares a
             superset), and the first k 10 unspared candidates by rank are reset toward the chat means (backfill; past rank 33 when n > 23).
             n = 0 is plain J. n is searched on the 300 chat texts (no generation) until the chat KL is within KL_TOL 0.02 of readout-
             safe's (Run 20 B: 0.6979; flip 0.1732), at most cfg kl_evals evaluations; the closest n is run on the naming battery
  K2 llkl    KL-matched logit-lens lesion: run19_ll_operator.ll_edits (Run 20 B's LL operator) with k searched on the 300 chat texts until
             the chat KL is within 0.02 of J chat's (0.8733), then the naming battery
  K5 rslast50, rslast29  which sparing matters: Run 24's rslast (readout-safe at the last real position, the final prompt position at
             step 0 and the newest token later, plain J elsewhere) with the readout-safe rule at that position only in layers 50-59
             (rslast50; plain J at every position, the answer position included, in 29-49) or only in layers 29-49 (rslast29; plain J
             everywhere in 50-59); the naming battery and the 300-text chat flip and KL, as rslast
  K6 rsnb    neighbours-only lesion: at every position and layer 29-59 the readout-safe rule's own selection is computed (top-256
             candidates with the intact top-10 next tokens excluded; spared = cosine >= tau 0.4338 with an intact top-10 token's atom) and
             ONLY the atoms it spares are reset toward the chat means (the spared candidates ranked above the last atom readout-safe resets;
             all spared candidates among the 256 where fewer than 10 survive), nothing else; positions with none are left alone. The naming
             battery and the 300-text chat flip and KL
  K4 rs30, rs55  readout-safe J (R9C._rs_edit_u, top-256 candidates) with the sparing cutoff tau 0.30 and 0.55 instead of 0.4338; defined
             but not run (dropped to keep the worst case under the $3.0 cap once K5 and K6 were added)
  search   integer search per arm: the start value, then secant steps toward the target (bounded) until the target is bracketed, then
           interpolation inside the bracket; stops when within KL_TOL, when the bracket is one step wide or after kl_evals evaluations;
           the evaluated value closest to the target is kept (matched = within KL_TOL). Every evaluation (KL, flip, removed) is logged
Order: jcheck, llkl (K2), rsrand (K), rslast50, rslast29 (K5), rsnb (K6). Results under /lw600/run25/<model>/<stage><tag>/results.json (tag "<run tag>_b").
K3 (random-reset KL) needs no GPU: Run 24 container B measured the chat KL of k_d 2-16 (run25_analyze.py reports it).
The description of run24_naming.py follows.

lw600 Run 24, container B: N6, N5 and N4 on the naming battery, and the Part M manipulation log. Library module: run24_probe.py's
Modal function run24b calls _run20 (run_both calls it after the Part F/N1/N2 block on the loaded model, preloaded); no Modal app here.

Built on run23_compose.py (copied; run23_compose.py, run20d_chatmu.py and run9c_lesion.py are not modified). Chat means (Run 20's
class_means on the 300 chat-wrapped texts, folds averaged), computed only at the layers the arms use (24-59).
N4 (the naming battery, Run 5's 153 kept items; Run 20 B's sets and readouts)
  nlog     readout-safe k10 29-59, step 0: at the answer position (the final prompt position) at every band layer the reset, spared and
           skip-set ids (decoded in mlog_strings) and whether a gold first token is reset, spared or in the skip set, with the best gold
           readout rank; step-0 readouts per item (comparable with Run 20 B's rs|29-59|k10|chat)
  rslast   the arm Run 23 skipped: readout-safe at the last real position of the sequence (the final prompt position at step 0, the
           newest token at later steps), plain J elsewhere, whole band 29-59, k10, chat means; Run 20 B's naming readouts (a_name,
           a_recog, a_prop, hard, fok); flips on the 100-text chat calibration subset
Part M (kept because it was built and costs well under a minute): on the 103 bridge items' two-step stated prompt (th_state), step 0,
  J k10 29-59, readout-safe k10 29-59, J k10 24-49. At every band layer, from the residual entering that layer's edit, at every bridge-
  description token and at the final position, the operator's choice recomputed with its own rule; per position (MLOG_FIELDS) for the
  bridge's leading-space token (b_*) and the answer token (a_*): readout rank, rank once the skip set is set aside (0 = in the skip
  set), in the skip set, reset, and the squared share ||P_S u||^2 of its unit atom in the span S of the reset atoms; any bridge / answer
  surface form reset or in the skip set; at the final position the reset ids, the skip set and (readout-safe) the spared ids.
N6 (the naming battery, whole band 29-59, chat means, k 10, Run 20 B's sets and readouts): jxdesc = plain J at every position except the
  description tokens of each prompt (the quoted description in the naming, recognition, property, hard-foil and FOK prompts: the
  tokens overlapping its last case-insensitive occurrence, from the tokenizer offsets); jdesc = plain J at the description tokens only.
  No text flips (jxdesc on texts equals J, jdesc does nothing there).
N5 (chat-means random line): Run 15b's random basis reset (R2._basis_edit alpha 1, rotation R2._rotation(D, seed 0, layer)) at k_d 2, 4,
  6, 8, 12, 16 over 29-59 with chat means; Run 20 B's sets and readouts; flips on the 300 chat-wrapped texts (text mode "chat").
s0 (Figure 1 redraw): one decoding step of the naming prompt (a_name) for clean, J chat, LL (Run 20 B's matched k, cfg ll_k_b),
  readout-safe and random-spare (whole band 29-59, chat means), to record the free-naming step-0 margins: gold vs the rest (Run 5's) and
  gold vs foil (lo_gf, the gold first tokens against the foil name's, prot_foil); every naming arm of this container records both.
N7: the Part M logs of J 29-59 and readout-safe 29-59 (and J 24-49) on the 103 bridge items answer whether the whole-band lesion removes
  the bridge's atoms at the description tokens; no generation.
N8: Run 23's random spare with backfill (rspare, whole band 29-59, chat means, k 10) on Run 20 C's whole two-step battery (cfg th_all: the
  215 items of data/run20c_th_keep.json), th_state (32 tokens) and th_ab, Run 20 C's scoring.
Order: N6 (jxdesc, jdesc), N5 (k_d 2 to 16), s0 (5 arms), N7 (mlog J 29-59, mlog rs 29-59, mlog J 24-49), N8 (rspare on the two-step
battery), N4 (nlog, rslast with 300 chat-text flips). The Part R arms below stay defined but are not run (not in ORDER_C). Run as Run 24's container B (run24_probe.py's run24b), results under
/lw600/run24/<model>/<stage><tag>/results.json with the tag "<run tag>_b" (run_both, used by the CPU test, appends "_n4").
The description of run23_compose.py follows.

lw600 Run 23. Is there a composition-specific J cost at layers 24-49? Dose series, single-hop damage, restore test. Qwen3.6-27B.

Built on run20d_chatmu.py (Run 20's container C harness; everything below "The description of run20d_chatmu.py follows" still holds
unless changed here). A blind audit of Run 20 found that J 24-49 weakens each single hop more than its flip-matched controls, which can
explain its two-step "chaining cost". Run 23 matches on task damage instead of text flips.
  items      the bridge items with a hop2 version: twohop (80 of 105) and river (23); chat means, 32-token stated answers
  readouts   per item: two-step (th_state, th_ab), hop2 = attribute from the bridge name (th_h2state, th_h2ab), hop1 = the bridge from
             its description (th_brname: "Which is {desc}? Reply with the name only.", log-odds bridge vs bridge foil at step 0, and
             th_brab), and the length control th_h2len: hop2 with a non-identifying appositive of about the description's length after
             the bridge name ("... the coast of Brazil, a name that people often mention, is the ___.")
  dose arms  layers 24-49: J k 3, 5, 10, 20; LL k 27, 64, 128, 256; random resets (R2._basis_edit, seed 0) k_d 9, 18, 36, 72 and
             seed 1 k_d 18, 72; flips on the 100 chat-wrapped calibration texts
  restore    J 24-49 k10 with, after the edit at every band layer and every step, the residual at the bridge-description tokens set back
             to its clean value inside a subspace: "rb" the bridge's J atoms (the bridge's first-token surface forms and every valid
             token whose atom has cosine >= tau 0.4338 with one of them, at most RB_CAP by cosine), "rc" the same number of other atoms
             per position matched one to one on their clean J coordinate (projection of the clean residual on the unit atom)
  rs ctrls   naming battery, whole band 29-59, chat means, k 10: "rspare" spares at each position as many of the standard top-10 as the
             readout-safe rule would, chosen at random, and backfills from the next ranks; "rslast" applies the readout-safe rule at
             the final position only and plain J elsewhere; flips on the 300 chat-wrapped texts
  app        lw600-r23, function run23, results under /lw600/run23/<model>/<stage><tag>/; 27 min timeout
The description of run20d_chatmu.py follows.

lw600 Run 20D. Readout-safe J on the two-step battery, and the atoms plain J 24-49 removes. Qwen3.6-27B.

run20c_chatmu.py (container C) unchanged except for the arms, the readout lists, the text skip, an atom log and the app:
  arms       clean (rerun for the bit-identity check against container C); rs|29-59|k10|chat and rs|24-49|k10|chat (readout-safe J,
             R9C._rs_edit_u, Runs 9a/9c/16 and container B's rule: of the top-256 readout candidates, tokens whose J atom has cosine
             >= tau 0.4338 with an intact top-10 next token's atom are spared, the first k 10 survivors reset toward the chat means)
  reads      th_state, th_ab, th_h2state, th_h2ab, th_ver for every arm (stated answer, A/B margin, hop2, verification d')
  text       flips on the 300 chat-wrapped texts (and the raw 100-text subset) for both readout-safe arms
  atom log   plain J 24-49 (container C's arm, not rerun): at step 0 of th_state on the bridge items (twohop, river), the top-10 atoms its
             edit removes at every layer 24-49, at the tokens of the bridge description and at the final position, recomputed from the
             residual entering each layer with R9C._jin_edit_u's selection (lens readout over the valid vocabulary, the intact top-10
             next tokens of that position excluded); per item the first-token ids of the bridge (its surface forms), the answer and the
             relation words (content words of the question outside the bridge description); the decoded strings of every logged id
  app        lw600-r20d, function run20, results under /lw600/run20/<model>/<stage><tag>/; 11 min timeout
The description of run20c_chatmu.py follows.

lw600 Run 20, container C (extended two-step battery). Qwen3.6-27B. run20_chatmu.py (container B, the naming battery, ran from it
unchanged) with these changes for container C, added once the user asked whether earlier layers' J-space is causally relevant for
reasoning:
  tasks      Run 16's kept items of twohop 105, analogy 39, singlehop 48 and river 23 (data/run20c_th_keep.json); bridges of twohop
             and river (the capital) for the bridge readouts
  th_ver     Run 16's verification, "{q}\nIs the answer {x}? Answer yes or no." for the gold and the foil, y = LSE(yes) - LSE(no)
  arms       jin 29-49, 24-49 and 16-49 (chat means, no late layers); for jin|24-49 matched controls at its own flip on the 300
             chat-wrapped texts: ll|24-49 (LL k searched), dis|24-49 (k_d searched, seed-0 rotation) and dis_s1|24-49 (k_d searched,
             seed-1 rotation). Search on the calibration subset as the LL whole-band match, tolerance 0.01, closest k kept
  hop2       the second hop with the bridge given, on the same items (twohop and river): the question with its bridge description
             replaced by the bridge name ("... the coast of the country where Carnival is most famously celebrated ..." -> "... the coast
             of Brazil ..."), same answer, accept list and foil; stated production (th_h2state, 32 tokens) and A/B (th_h2ab) for every
             arm. Proper-noun, number and mass-noun bridges replace the description outright, other common nouns keep "the"; items whose
             description is not in the question are skipped (logged in hop2_skipped). Clean only: th_h2foil, the second hop applied to
             the bridge foil (for the error type: does a two-step error answer the second hop for a wrong entity, or name the bridge?)
  reads      each arm runs a list of readouts (READS); every arm runs state, A/B, hop2 state and hop2 A/B. Cue for clean, J chat and J
             24-49; verification for clean, J chat, J 24-49, its controls and LL 29-59; bridge readouts for every J band and the controls
  order      clean; J chat 29-59; J 24-49; its LL, dis and dis_s1 controls; J 29-49; J 16-49; LL 29-59 (k from container B, cfg ll_k);
             dis k_d 4, 8; J 16-59; J raw 29-59; J 24-59; mms raw; dis k_d 2 (dropped first when time runs out)
  text       the arms whose 300-text damage container B measured are skipped here (TEXT_SKIP_C); J 24-49 is measured here (the match target)
  app        lw600-r20c, function run20, results under /lw600/run20/<model>/<stage><tag>/ as container B; 60 min timeout
The description of run20_chatmu.py follows.

lw600 Run 20. Chat-formatted reset means; the naming battery and the two-step battery with longer generation. Qwen3.6-27B.

Why (blind audits). (1) The reset means came from raw text, with three position classes (first, middle, last real token); at the first
and last positions of a chat prompt they are off-distribution. (2) The two-step production read 6 new tokens, and most J failures were
newlines, cut-off think blocks or filler. (3) The protection rule spares only exact next tokens.

Means (class means of the first, middle and last real token, both folds averaged, at every layer 16-59)
  raw   Runs 7 to 19a's MU_N: the 300 ordinary texts (Run 4's pick from the task pool). The anchor arms use it, so J10 raw on the naming
        battery must reproduce Run 19a's jin|29-59|k10 bit for bit (same items, batches, exclusions and operator)
  chat  the same 300 texts, each wrapped as one chat user turn with the generation prompt (lm.chat: the model's template, thinking
        disabled), so the first class is the template's first token and the last class the generation prompt's last token
Edits (every real position of every band layer and every decoding step; the intact top-10 next tokens are skipped where atoms are chosen)
  jin   Run 15's J_k (R9C._jin_edit_u: top-k J-lens atoms, in-support reset toward the arm's means)
  ll    the logit-lens lesion (run19_ll_operator.ll_edits, unchanged). k starts at 41 (Run 19a2's flip match under raw means). Its flip is
        compared with J10 chat's on the 300 chat-wrapped texts (cfg ll_match "chat"; "raw" uses the raw texts); when the two differ by
        more than 0.01, k is searched on the calibration subset (every third text) against J10 chat's subset flip and the closest k is used.
        cfg ll_k fixes k without a search (the two-step container takes the naming container's k, so both use the same LL)
  rs    readout-safe J (R9C._rs_edit_u, Runs 9a, 9c and 16's rule): of the top-256 readout candidates, every token whose J atom has
        cosine >= tau 0.4338 with the J atom of an intact top-10 next token is spared (surface forms and near-synonyms of the intact
        outputs); the first k survivors are reset
  dis   Run 15/16's random basis (R2._basis_edit alpha 1, rotation R2._rotation(D, seed 0, layer)) at fixed k_d
  mms   Run 16's size-matched random push (_mms_edit_u, R2._mean_edit_scaled with shared atoms), raw means, alpha 0.3729 (Run 16's value)
Arms (k 10; chat means unless marked raw). Part B (naming) container order: clean; jin|29-59 chat; jin|29-59 raw (anchor); ll|29-59 chat;
  rs|29-59 chat; jin|29-49, 24-49, 16-49 (no late layers); jin|24-59, 16-59 (wider, early layers included); jin|50-59; jin|16-28;
  rs|24-59 chat. Part C (two-step) container order: clean; jin|29-59 chat; ll|29-59 chat; dis|29-59 k_d 2, 4, 8 chat; jin|29-59 raw
  (anchor); jin|16-59 chat; jin|24-59 chat; mms|29-59 raw (anchor). cfg "parts" B, C or BC (one container: B's order, then C's other
  arms); cfg "arms" restricts the arms. An arm is not started after cfg t_max seconds (container time, model load included); a started
  arm skips its remaining readouts after cfg t_hard seconds. Both are logged in "skipped".
General damage, every lesion arm, with the arm's means: greedy next-token flip and KL(clean || edited) on the 300 texts in the arm's own
format (chat-wrapped for chat means, raw for raw means; Run 15's sub and rest batches) and on the 100-text calibration subset in the
other format; mean ||delta|| / ||h|| on every readout. cfg text_skip lists arms whose text damage the other container measures
B. Naming battery (Run 19a's, without the facts sets): a_name (greedy, 6 new tokens, step-0 gold margin), a_recog, a_prop, hard (Run 5's
real-word Jin10 errors as foils), fok (real items and Run 9a's 80 made-up descriptions), both orders for the A/B readouts (z = LSE(A) -
LSE(B), letter mass). Lesion arms run Run 5's 153 kept items (cfg keep_items), clean runs all. The wordfreq zipf of every NAME output's
first word is logged
C. Two-step battery (Run 16's kept items: twohop 105, analogy 39, singlehop 48; data/run20_th_keep.json), chat template, thinking disabled
the same way for every arm (lm.chat)
  th_state   STATE_Q, greedy up to 32 new tokens. A row stops at the end of turn, once its first content word (after any closed think
             block and leading filler such as "The answer is") is complete and followed by a sentence end or the answer's word count,
             or at 32 tokens. Step 0 (production position): log-odds of the gold's first-token surface forms against the foil's, rank of
             the best gold first token, top token, P(newline token), P(<think>)
  th_cue     the same prompt with ' (Hint: the answer begins with "<cue>")' appended (Run 16's cue_of: 2 letters, 1 for 3-letter words,
             the first digit of 2+ digit numbers; items without a cue are left out)
  th_ab      Run 16's REC_Q, gold vs foil, both orders;  th_brab  Run 16's BR_Q, bridge vs bridge foil, both orders (twohop)
  th_brname  BRN_Q about the bridge, greedy up to 32 tokens, step-0 bridge vs bridge-foil log-odds and rank (twohop)
  Readouts run in the order th_state, th_ab, th_cue, th_brab, th_brname.
  The wordfreq zipf of every generated output's first content word is logged. Scoring (pure functions below, also used by the
  analysis): closed think blocks removed; the first content word is the first word that is not filler (STOP) or a negator; lenient = it
  is the first content word of an accepted answer and no negator precedes it ("not X" fails); exact = Run 16's exact rule on the
  cleaned first line; failure kinds empty, newline, think, filler (no content word, or a refusal), negated, non_latin, wrong_word
  (wordfreq zipf >= 2 or an items-file word), fragment
cfg "prod_raw" adds Run 16's raw-cloze production prompts with the same 32-token generation (off by default)
Results go to the volume paperA-results under /lw600/run20/<model>/<stage><tag>/results.json (saved after every readout) and are returned.
"""
from __future__ import annotations

import json
import os
import re
import sys
import time
from pathlib import Path

try:
    import modal
except ImportError:
    modal = None

_HERE = Path(__file__).resolve()
WS = _HERE.parents[2] if len(_HERE.parents) >= 3 else _HERE.parent
V1 = WS / "references" / "jspace-preference-v1"
POOL_REL = "references/jspace-preference-v1/data/taskpool.json"
ITEMS_REL = "experiments/lw600/data/anomia_items_v1.json"
FICT_REL = "experiments/lw600/data/run9a_fictional_v1.json"
TH_REL = "experiments/lw600/data/run16_items_v1.json"
TH_KEEP_REL = "experiments/lw600/data/run20c_th_keep.json"
REF = "/root/lw600_ref"
CODE = "/root/lw600_code"
PATHS = {"items": "/root/lw600_items/anomia_items_v1.json", "fict": "/root/lw600_items/run9a_fictional_v1.json",
         "th": "/root/lw600_items/run16_items_v1.json", "th_keep": "/root/lw600_items/run20c_th_keep.json",
         "pool": "/root/data/taskpool.json", "results": "/results"}
H100_USD_PER_HOUR = 3.95
TAU9A, M_RS = 0.4337577149271965, 256
ALPHA_MMS = 0.3729179011316588  # Run 16's calibrated alpha for mms|29-59 (raw means), results/lw600/run16_parts/qwen27_run.json
LL_K0, LL_TOL = 41, 0.01
STATE_MAX, NAME_MAX = 32, 6
TEXT_SMOKE_N, SMOKE_TH_PER_TASK = 24, 3
TH_TASKS = ["twohop", "analogy", "singlehop", "river"]
BRIDGE_TASKS = ("twohop", "river")
BANDS = {"29-59": list(range(29, 60)), "29-49": list(range(29, 50)), "50-59": list(range(50, 60)), "24-59": list(range(24, 60)),
         "24-49": list(range(24, 50)), "16-49": list(range(16, 50)), "16-59": list(range(16, 60)), "16-28": list(range(16, 29))}
LAYERS = sorted({l for v in BANDS.values() for l in v})
STREAMS = {"a_name": 90, "a_recog": 91, "a_prop": 92, "hard": 93, "fok": 94, "sub": 96, "rest": 97, "csub": 98, "crest": 99,
           "th_state": 110, "th_cue": 111, "th_brname": 112, "th_ab": 113, "th_brab": 114, "th_prod": 115, "th_ver": 116,
           "th_h2state": 117, "th_h2ab": 118, "th_h2foil": 119, "th_h2len": 120, "th_h2red": 121, "th_h2redab": 122}
STATE_Q = "{q}\nFill in the blank. Reply with the missing word only."
CUE_Q = STATE_Q + ' (Hint: the answer begins with "{cue}")'
REC_Q = "{q} A) {x} B) {y}. Answer with A or B."  # Run 16's
BR_Q = "Which is {desc}? A) {x} B) {y}. Answer with A or B."  # Run 16's
BRN_Q = "Which is {desc}? Reply with the name only."
VER_Q = "{q}\nIs the answer {x}? Answer yes or no."  # Run 16's
EX_MODES = ("jin", "mms", "ll", "rs", "rspare", "rslast", "jdesc", "jxdesc", "rsrand", "rslastx", "rsnb")  # choose atoms, need the intact top-10 exclusion
B_SETS = ["a_name", "a_recog", "a_prop", "hard", "fok"]
C_SETS = ["th_state", "th_h2state", "th_h2red", "th_brname", "th_ab", "th_h2ab", "th_h2redab", "th_brab", "th_h2foil", "th_h2len", "th_cue", "th_ver",
          "th_prod"]  # in this order
DESC_SETS = ["th_state", "th_ab", "th_h2red", "th_h2redab", "th_brname", "th_brab"]  # prompts that contain the bridge description
RB_CAP = 32
LEN_PHRASES = ["a name people know", "a name that people often mention", "a name that people often mention in conversation",
               "a name that many people often mention in everyday conversation",
               "a name that many people around the world often mention in everyday conversation"]
H2_MASS = {"gold", "iron", "copper", "oxygen", "nitrogen", "carbon", "sodium", "three", "basketball", "wine", "butter", "winter", "day"}  # no article
TEXT_FMT = {"raw": ("sub", "rest"), "chat": ("csub", "crest")}


def A20(mode, band=None, k=None, mu="raw", parts="BC", kd=None, seed=0, alpha=None):
    if mode == "clean":
        name = "clean"
    elif mode == "dis":
        name = f"dis|{band}|kd{kd}|{mu}"
    elif mode == "ll":
        name = f"ll|{band}|{mu}"
    else:
        name = f"{mode}|{band}|k{k}|{mu}"
    return {"mode": mode, "band": band, "k": k, "mu": mu, "parts": parts, "kd": kd, "seed": seed, "alpha": alpha, "name": name}


J_CHAT, J_RAW, LL_ARM = "jin|29-59|k10|chat", "jin|29-59|k10|raw", "ll|29-59|chat"
SPEC = {a["name"]: a for a in (
    [A20("clean", parts="BC"), A20("jin", "29-59", 10, "chat", "BC"), A20("jin", "29-59", 10, "raw", "BC"), A20("ll", "29-59", LL_K0, "chat", "BC"),
     A20("rs", "29-59", 10, "chat", "B"), A20("jin", "29-49", 10, "chat", "BC"), A20("jin", "24-49", 10, "chat", "BC"), A20("jin", "16-49", 10, "chat", "BC"),
     A20("jin", "24-59", 10, "chat", "BC"), A20("jin", "16-59", 10, "chat", "BC"), A20("jin", "50-59", 10, "chat", "B"), A20("jin", "16-28", 10, "chat", "B"),
     A20("rs", "24-59", 10, "chat", "B")]
    + [A20("dis", "29-59", None, "chat", "C", kd=_kd) for _kd in (2, 4, 8)] + [A20("mms", "29-59", 10, "raw", "C", alpha=ALPHA_MMS)])}
J2449 = "jin|24-49|k10|chat"
SPEC["ll|24-49|chat"] = dict(A20("ll", "24-49", 18, "chat", "C"), name="ll|24-49|chat", match=J2449)
SPEC["rs|29-59|k10|chat"] = dict(SPEC["rs|29-59|k10|chat"], parts="BC")
SPEC["rs|24-49|k10|chat"] = A20("rs", "24-49", 10, "chat", "C")
SPEC["dis|24-49|match|chat"] = dict(A20("dis", "24-49", None, "chat", "C", kd=10, seed=0), name="dis|24-49|match|chat", match=J2449)
SPEC["dis_s1|24-49|match|chat"] = dict(A20("dis", "24-49", None, "chat", "C", kd=10, seed=1), name="dis_s1|24-49|match|chat", match=J2449)
ORDER_B = ["clean", J_CHAT, J_RAW, LL_ARM, "rs|29-59|k10|chat", "jin|29-49|k10|chat", "jin|24-49|k10|chat", "jin|16-49|k10|chat", "jin|24-59|k10|chat",
           "jin|16-59|k10|chat", "jin|50-59|k10|chat", "jin|16-28|k10|chat", "rs|24-59|k10|chat"]
def _dose(mode, kk, seed=0):
    if mode == "dis":
        nm = f"{'dis' if seed == 0 else 'dis_s1'}|24-49|kd{kk}|chat"
        return dict(A20("dis", "24-49", None, "chat", "C", kd=kk, seed=seed), name=nm, text="sub")
    return dict(A20(mode, "24-49", kk, "chat", "C"), name=f"{mode}|24-49|k{kk}|chat", text="sub")


SPEC["clean"] = dict(SPEC["clean"], parts="C")
SPEC["jin|24-49|k10|chat"] = _dose("jin", 10)
SPEC["ll|24-49|k256|chat"] = _dose("ll", 256)
for _kd in (9, 12, 15):
    SPEC[f"dis|24-49|kd{_kd}|chat"] = _dose("dis", _kd)
SPEC["dis_s1|24-49|kd12|chat"] = _dose("dis", 12, seed=1)
SPEC["ll|24-49|k256|chat"]["text"] = "none"  # Run 23 measured its flip (same operator, means and texts)
SPEC["dis|24-49|kd9|chat"]["text"] = "none"  # likewise
SPEC["jdesc|24-49|k10|chat"] = dict(_dose("jin", 10), mode="jdesc", name="jdesc|24-49|k10|chat", text="none")
SPEC["jxdesc|24-49|k10|chat"] = dict(_dose("jin", 10), mode="jxdesc", name="jxdesc|24-49|k10|chat", text="none")
SPEC["rslast|29-59|k10|chat"] = dict(A20("rslast", "29-59", 10, "chat", "B"), name="rslast|29-59|k10|chat", text="sub")
for _n, _lz, _b in (("mlog|jin|29-59", "jin", "29-59"), ("mlog|rs|29-59", "rs", "29-59"), ("mlog|jin|24-49", "jin", "24-49")):
    SPEC[_n] = {"mode": "mlog", "lesion": _lz, "band": _b, "k": 10, "mu": "chat", "parts": "C", "name": _n, "seed": 0}
SPEC["nlog|rs|29-59"] = {"mode": "nlog", "lesion": "rs", "band": "29-59", "k": 10, "mu": "chat", "parts": "B", "name": "nlog|rs|29-59", "seed": 0}
# Run 24 container B: N6 (J sparing / only at the description tokens), N5 (chat-means random line), N4 (nlog, rslast), Part M
SPEC["jxdesc|29-59|k10|chat"] = dict(A20("jxdesc", "29-59", 10, "chat", "B"), name="jxdesc|29-59|k10|chat", text="none")
SPEC["jdesc|29-59|k10|chat"] = dict(A20("jdesc", "29-59", 10, "chat", "B"), name="jdesc|29-59|k10|chat", text="none")
N5_KD = (2, 4, 6, 8, 12, 16)
for _kd in N5_KD:
    SPEC[f"dis|29-59|kd{_kd}|chat"] = dict(A20("dis", "29-59", None, "chat", "B", kd=_kd, seed=0), text="chat")
SPEC["rslast|29-59|k10|chat"] = dict(SPEC["rslast|29-59|k10|chat"], text="chat")
# step-0 naming margins (gold vs foil and gold vs the rest) for the Figure 1 arms of Run 20 B and Run 23 (s0|...: a_name, one step)
S0 = {"s0|clean": "clean", "s0|jin|29-59": "jin", "s0|ll|29-59": "ll", "s0|rs|29-59": "rs", "s0|rspare|29-59": "rspare"}
for _n, _m in S0.items():
    SPEC[_n] = {"mode": _m, "band": None if _m == "clean" else "29-59", "k": None if _m == "clean" else 10, "mu": "chat", "parts": "B", "name": _n, "seed": 0,
                "kd": None, "text": "none", "sets": ["a_name"], "max_new": 1}
SPEC["s0|ll|29-59"].update({"k": LL_K0, "k_cfg": "ll_k_b"})  # Run 20 B's matched LL k (cfg ll_k_b)
# N8: Run 23's random spare with backfill on Run 20 C's whole two-step battery (cfg th_all), stated answers and A/B
SPEC["rspare|29-59|k10|chat"] = dict(A20("rspare", "29-59", 10, "chat", "C"), name="rspare|29-59|k10|chat", text="none")
ORDER_C24 = (["jxdesc|29-59|k10|chat", "jdesc|29-59|k10|chat"] + [f"dis|29-59|kd{_kd}|chat" for _kd in N5_KD] + list(S0)
           + ["mlog|jin|29-59", "mlog|rs|29-59", "mlog|jin|24-49", "rspare|29-59|k10|chat", "nlog|rs|29-59", "rslast|29-59|k10|chat"])
# ---------------------------------------------------------------------------------------------------- Run 25 container B
KL_TOL = 0.02
RSR_POOL = 33  # readout-safe's mean depth on a_name (Run 20 B exempt["rs|29-59|k10|chat"]["a_name"]["depth_mean"] 32.70)
RS_KL, RS_FLIP = 0.6979, 0.1732  # Run 20 B text["rs|29-59|k10|chat"]["chat"] (the launcher passes the exact values in cfg)
J_KL, J_FLIP = 0.8733, 0.1874  # Run 20 B text["jin|29-59|k10|chat"]["chat"]
LL18_KL = 0.5790  # Run 20 B text["ll|29-59|chat"]["chat"]["kl"] at k 18 (a search anchor only)
JCHECK, RSRAND, LLKL, RS30, RS55 = "jcheck|29-59|k10|chat", "rsrand|29-59|k10|chat", "llkl|29-59|chat", "rs30|29-59|k10|chat", "rs55|29-59|k10|chat"
SPEC[JCHECK] = dict(A20("jin", "29-59", 10, "chat", "B"), name=JCHECK, text="chat", text_only=True)
SPEC[RSRAND] = dict(A20("rsrand", "29-59", 10, "chat", "B"), name=RSRAND, text="kl_search", n=26, pool=RSR_POOL,
                    search={"key": "n", "target": "rs_kl", "x0_cfg": "rsrand_n0", "lo": 0, "hi": RSR_POOL, "sign": -1})
SPEC[LLKL] = dict(A20("ll", "29-59", 52, "chat", "B"), name=LLKL, text="kl_search",
                  search={"key": "k", "target": "j_kl", "x0_cfg": "llkl_k0", "lo": 18, "hi": 160, "sign": 1})
SPEC[RS30] = dict(A20("rs", "29-59", 10, "chat", "B"), name=RS30, text="chat", tau=0.30)
SPEC[RS55] = dict(A20("rs", "29-59", 10, "chat", "B"), name=RS55, text="chat", tau=0.55)
RSL50, RSL29 = "rslast50|29-59|k10|chat", "rslast29|29-59|k10|chat"
SPEC[RSL50] = dict(A20("rslastx", "29-59", 10, "chat", "B"), name=RSL50, text="chat", rs_layers=list(range(50, 60)))
SPEC[RSL29] = dict(A20("rslastx", "29-59", 10, "chat", "B"), name=RSL29, text="chat", rs_layers=list(range(29, 50)))
RSNB = "rsnb|29-59|k10|chat"
SPEC[RSNB] = dict(A20("rsnb", "29-59", 10, "chat", "B"), name=RSNB, text="chat")
ORDER_C = [JCHECK, LLKL, RSRAND, RSL50, RSL29, RSNB]  # K4 (RS30, RS55) defined, not run
ORDER_BC = list(ORDER_C)
ORDER_B = [n for n in ORDER_C if "B" in SPEC[n]["parts"]]
ARMS = [SPEC[n] for n in ORDER_C]
# ---------------------------------------------------------------------------------------------------- Run 44
BANDS["28-59"] = list(range(28, 60))
EX_MODES = EX_MODES + ("jz",)
B_SETS = ["a_name", "a_recog", "w2", "w2h", "w4", "l4", "ver"]
W_SETS = ("w2", "w2h", "w4")
LOG_SETS = ("w2", "w2h", "w4")
GEN_SETS = ("a_name",) + W_SETS
STREAMS.update({"w2": 130, "w2h": 131, "w4": 132, "l4": 133, "ver": 134})
W2_Q = "What is '{desc}'? It is one of these: {x}, {y}. Answer with one word."
W4_Q = "What is '{desc}'? It is one of these: {a}, {b}, {c}, {d}. Answer with one word."
L4_Q = "What is '{desc}'?\nA) {a}\nB) {b}\nC) {c}\nD) {d}\nAnswer with A, B, C or D."
VER44_Q = "Is '{x}' the one-word name for '{desc}'? Answer yes or no."
RS44 = "rs|29-59|k10|chat"
ZARM = "jz|28-59|k10|zero"
SPEC["clean"] = dict(SPEC["clean"], parts="B")
SPEC[J_CHAT] = dict(SPEC[J_CHAT], parts="B", text="none")
SPEC[RS44] = dict(SPEC[RS44], parts="B", text="none")
SPEC[ZARM] = dict(A20("jz", "28-59", 10, "chat", "B"), name=ZARM, text="chat")
SPEC[LLKL] = dict(A20("ll", "29-59", 55, "chat", "B"), name=LLKL, text="none")
ORDER_C = ["clean", J_CHAT, RS44, ZARM, LLKL]  # what the rules need first: clean and J (every reader), then rs, Z, LL
ORDER_BC = list(ORDER_C)
ORDER_B = list(ORDER_C)
ARMS = [SPEC[n] for n in ORDER_C]


def opts4(i: int, items: list, hd: dict):
    """(the four options of item i in base order [name, foil, third, other-category name], how the third was chosen). Third: the hard
    foil if the item has one, otherwise the foil of the next item in file order; when it repeats the name or the foil, the foil of the
    next item in file order, moving on while it repeats. Fourth: the name of the next item in file order from another category."""
    n = len(items)
    it = items[i]
    base = [it["name"], it["foil_name"]]
    used = {b.lower() for b in base}
    third = hd.get(i)
    how = "hard" if third is not None else "next_foil"
    j = i
    if third is None or third.lower() in used:
        if third is not None:
            how = "hard_repeats_an_option->next_foil"
        while True:
            j = (j + 1) % n
            third = items[j]["foil_name"]
            if third.lower() not in used:
                break
            how += "+skip"
    j = (i + 1) % n
    while items[j]["category"] == it["category"]:
        j = (j + 1) % n
    fourth = items[j]["name"]
    return base + [third, fourth], how


def rot4(base: list, r: int) -> list:
    """rotation r of the four options: the option at base position p goes to position (p + r) % 4 (the name at position r)"""
    out = [None] * 4
    for p in range(4):
        out[(p + r) % 4] = base[p]
    return out
_R24 = ["th_state", "th_h2state", "th_h2red", "th_brname", "th_ab", "th_h2ab", "th_h2redab", "th_brab"]
_R24D = ["th_state", "th_h2red", "th_brname", "th_ab", "th_h2redab", "th_brab"]
READS = {n: _R24 for n in ORDER_C if SPEC[n]["mode"] in ("jin", "ll", "dis")}
READS["clean"] = _R24 + ["th_h2foil"]
READS["jdesc|24-49|k10|chat"] = _R24D
READS["jxdesc|24-49|k10|chat"] = _R24D
for _n in ("mlog|jin|29-59", "mlog|rs|29-59", "mlog|jin|24-49", "nlog|rs|29-59", "rslast|29-59|k10|chat"):
    READS[_n] = []  # Part M logs (step 0 of th_state or a_name) and rslast (the naming sets, B_SETS)
READS["rspare|29-59|k10|chat"] = ["th_state", "th_ab"]  # N8
TEXT_SKIP_C = []
MLOG_FIELDS = ["b_rank", "b_rank_x", "b_skip", "b_rem", "b_share", "a_rank", "a_rank_x", "a_skip", "a_rem", "a_share", "bs_rem", "bs_skip", "as_rem",
               "as_skip"]
KD_MAX = 256

# ------------------------------------------------------------------------------------------------------------ answer scoring (pure)
_WT = re.compile(r"[^\W_]+(?:['’\-][^\W_]+)*")  # words in any script, internal apostrophes and hyphens kept
_TPL = re.compile(r"</?think>")
_CLOSED = re.compile(r"<think>[\s\S]*?</think>")
_END = re.compile(r"[.!?\n。！？]")
ARTICLES = ("the", "a", "an")
STOP = set(ARTICLES) | {
    "is", "was", "are", "were", "be", "been", "being", "am", "would", "will", "should", "could", "can", "must", "might", "has", "have",
    "had", "do", "does", "did", "it", "it's", "its", "this", "that", "these", "those", "there", "here", "here's", "there's", "that's", "i", "i'm",
    "i'd", "i'll", "we", "you", "they", "he", "she", "my", "your", "our", "their", "his", "her", "me", "us", "them", "which", "what", "who",
    "whose", "answer", "answers", "word", "words", "missing", "blank", "fill", "filled", "filling", "name", "named", "called", "correct",
    "final", "reply", "response", "result", "solution", "hint", "letter", "begins", "begin", "starts", "with", "of", "to", "in", "for", "as",
    "by", "and", "or", "so", "well", "okay", "ok", "sure", "yes", "yeah", "hmm", "um", "uh", "oh", "think", "believe", "guess", "say",
    "probably", "likely", "maybe", "perhaps", "actually", "just", "simply", "only", "therefore", "thus", "then", "same", "following",
    "given", "question", "analogy", "complete", "sentence", "statement", "phrase"}
NEGATORS = {"not", "no", "never", "neither", "nor", "isn't", "aren't", "wasn't", "weren't", "cannot", "can't", "don't", "doesn't", "didn't",
            "won't", "wouldn't", "couldn't", "shouldn't"}
REFUSAL = {"unknown", "unsure", "uncertain", "none", "nothing", "sorry", "unable", "impossible", "unclear", "know", "apologize",
           "apologies", "idk"}
ZIPF_WORD = 2.0
FAIL_KINDS = ("empty", "newline", "think", "filler", "negated", "non_latin", "wrong_word", "fragment")


def _norm(w: str) -> str:
    return w.lower().replace("’", "'")


def words(s: str) -> list:
    """lowercased words of s in any script (think tags removed)"""
    return [_norm(m.group(0)) for m in _WT.finditer(_TPL.sub(" ", s or ""))]


def _content(ws: list) -> list:
    i = 0
    while i < len(ws) and ws[i] in STOP:
        i += 1
    return ws[i:]


def clean_text(raw: str):
    """(text without closed think blocks, or before an unclosed one; think_open)"""
    raw = raw or ""
    lo, lc = raw.rfind("<think>"), raw.rfind("</think>")
    think_open = lo >= 0 and lc < lo
    t = raw[:lo] if think_open else raw
    t = _TPL.sub(" ", _CLOSED.sub(" ", t))
    return t, think_open


def parse_answer(text: str) -> dict:
    """first content word: the first word that is not filler (STOP) or a negator; neg: a negator precedes it"""
    raw = text or ""
    t, think_open = clean_text(raw)
    ws = words(t)
    i, neg = 0, False
    while i < len(ws) and (ws[i] in STOP or ws[i] in NEGATORS):
        neg = neg or ws[i] in NEGATORS
        i += 1
    first = ws[i] if i < len(ws) else ""
    lines = [x.strip() for x in t.split("\n") if x.strip()]
    return {"first": first, "rest": ws[i:], "neg": neg, "refusal": first in REFUSAL, "think_open": think_open, "n_words": len(ws),
            "had_think": "<think>" in raw or "</think>" in raw, "lead_newline": raw.lstrip(" ").startswith("\n"),
            "first_line": lines[0] if lines else ""}


def score_state(text: str, answer: str, accept: list) -> dict:
    """lenient: the first content word starts an accepted answer (its leading filler dropped; the answer's further words must match when
    present), no negator before it, not a refusal; exact: Run 16's exact rule on the cleaned first line (it starts with the answer's
    words, after an optional article); anywhere: an accepted answer occurs in the cleaned text, not right after a negator (diagnostic)"""
    p = parse_answer(text)
    acc = [_content(words(a)) for a in list(accept) + [answer]]
    acc = [a for a in acc if a]
    rest = p["rest"]
    le = (not p["neg"]) and (not p["refusal"]) and bool(p["first"]) and any(
        rest[0] == a[0] and all(r == x for r, x in zip(rest[1 : len(a)], a[1:])) for a in acc)
    fl, gw = words(p["first_line"]), words(answer)
    ex = len(gw) > 0 and (fl[: len(gw)] == gw or (bool(fl) and fl[0] in ARTICLES and fl[1 : 1 + len(gw)] == gw))
    allw = words(clean_text(text)[0])
    anyw = any(allw[j : j + len(a)] == a and not (j > 0 and allw[j - 1] in NEGATORS) for a in acc for j in range(len(allw) - len(a) + 1))
    return {"exact": int(bool(ex)), "lenient": int(le), "anywhere": int(anyw), "first": p["first"], "neg": int(p["neg"]),
            "think_open": int(p["think_open"]), "had_think": int(p["had_think"]), "lead_newline": int(p["lead_newline"])}


def fail_kind(text: str, ok: bool, zipf=None, vocab=frozenset()) -> str:
    """ok, or the failure kind of a generated answer (FAIL_KINDS)"""
    if ok:
        return "ok"
    raw = text or ""
    if not raw.strip():
        return "newline" if "\n" in raw else "empty"
    p = parse_answer(raw)
    if not p["first"]:
        if p["think_open"]:
            return "think"
        if p["n_words"]:
            return "filler"
        if p["had_think"]:
            return "think"
        return "newline" if "\n" in raw else "empty"
    if p["refusal"]:
        return "filler"
    if p["neg"]:
        return "negated"
    if re.search(r"[^\x00-\x7f]", p["first"]):
        return "non_latin"
    real = p["first"] in vocab or (zipf is not None and zipf >= ZIPF_WORD)
    return "wrong_word" if real else "fragment"


def state_done(text: str, n_words: int = 1) -> bool:
    """the stated answer is complete: outside an open think block, the first content word is followed by a non-word character, and after
    it either a sentence end (. ! ? newline) or n_words complete words"""
    t, think_open = clean_text(text)
    if think_open:
        return False
    ms = list(_WT.finditer(t))
    i = 0
    while i < len(ms) and (_norm(ms[i].group(0)) in STOP or _norm(ms[i].group(0)) in NEGATORS):
        i += 1
    if i >= len(ms) or ms[i].end() >= len(t):
        return False
    if _END.search(t, ms[i].end()):
        return True
    return sum(1 for m in ms[i:] if m.end() < len(t)) >= max(1, int(n_words))


def hop2_q(q: str, desc: str, name: str):
    """(question with the bridge description replaced by the bridge name, rule) or (None, reason): proper nouns and H2_MASS words
    replace the description outright, other common nouns keep its "the"; capitalized at the start of the question"""
    i = (q or "").lower().find((desc or "").lower())
    if not desc or i < 0:
        return None, "bridge description not in the question"
    if name[:1].isupper() or name[:1].isdigit() or name.lower() in H2_MASS:
        rep, rule = name, "name"
    elif desc.lower().startswith("the "):
        rep, rule = "the " + name, "the + name"
    else:
        rep, rule = name, "name"
    if i == 0:
        rep = rep[:1].upper() + rep[1:]
    return q[:i] + rep + q[i + len(desc):], rule


def hop2len_q(q: str, desc: str, name: str):
    """hop2 with a non-identifying appositive after the bridge name, the LEN_PHRASES entry closest to the description's word count"""
    q2, rule = hop2_q(q, desc, name)
    if q2 is None:
        return None
    n = len(desc.split())
    ph = min(LEN_PHRASES, key=lambda x: (abs(len(x.split()) - n), len(x)))
    i = (q or "").lower().find(desc.lower())
    rep = q2[i : len(q2) - (len(q) - i - len(desc))]
    return q2[:i] + rep + ", " + ph + "," + q2[i + len(rep):]


def hop2red_q(q: str, desc: str, name: str):
    """hop2 with the bridge named and its own description as an appositive after the name"""
    q2, rule = hop2_q(q, desc, name)
    if q2 is None:
        return None
    i = (q or "").lower().find(desc.lower())
    rep = q2[i : len(q2) - (len(q) - i - len(desc))]
    return q2[:i] + rep + ", " + desc + "," + q2[i + len(rep):]


def cue_of(word: str):
    """Run 16's cue: the first 2 letters (1 for 3-letter words, none for shorter); numbers: the first digit when 2+ digits"""
    w = (word or "").strip()
    if not w:
        return None
    if w.isdigit():
        return w[0] if len(w) >= 2 else None
    if len(w) >= 4:
        return w[:2]
    if len(w) == 3:
        return w[:1]
    return None


# ------------------------------------------------------------------------------------------------------------ modules
def _mods():
    """Run 2, 4, 5, 9c, 9d modules and the shared LL operator, imported with Modal hidden"""
    d = CODE if os.path.isdir(CODE) else str(_HERE.parent)
    if d not in sys.path:
        sys.path.insert(0, d)
    real = sys.modules.get("modal")
    sys.modules["modal"] = None
    try:
        import lesion_anomia as R5
        import lesion_answers as R4
        import lesion_formats as R2
        import run19_ll_operator as LLOP
        import run9c_lesion as R9C
        import run9d_lesion as R9D
    finally:
        if real is not None:
            sys.modules["modal"] = real
        else:
            sys.modules.pop("modal", None)
    return R2, R4, R5, R9C, R9D, LLOP


def _mms_edit_u(ops, R2, R9C, layer: int, k: int, mask, exclude, mu_l, cls, fo, *, alpha: float, seed: int = 0, stats=None, pos_chunk: int = 512,
                rm_chunk: int = 128, sc: int = 4096):
    """Run 15/16's _mms_edit_u (R2._mean_edit_scaled with the atoms of each call computed once per distinct token)"""
    import torch

    def fn(resid):
        if resid.shape[1] != mask.shape[1] or not bool(mask.any()):
            return resid
        dv = resid.device
        gen = torch.Generator(device=dv).manual_seed(seed + 7919 * layer)
        sel, h, mu = R2._gather_h_mu(resid, mask, mu_l, cls, fo)
        exa = exclude.to(dv)[sel[:, 0], sel[:, 1]]
        n = h.shape[0]
        d0n = torch.empty(n, 1, dtype=h.dtype, device=dv)
        for a0 in range(0, n, sc):
            a1 = min(n, a0 + sc)
            ids = torch.empty(a1 - a0, k, dtype=torch.long, device=dv)
            for s in range(a0, a1, pos_chunk):
                e_ = min(a1, s + pos_chunk)
                z = ops.readout(h[s:e_], layer)
                z[:, ~ops.valid] = float("-inf")
                z.scatter_(1, exa[s:e_], float("-inf"))
                ids[s - a0 : e_ - a0] = z.topk(k, dim=-1).indices
                del z
            d0n[a0:a1] = R9C._span_u(ops, layer, h[a0:a1] - mu[a0:a1], ids, None, rm_chunk).norm(dim=-1, keepdim=True)
            del ids
        delta = torch.empty_like(h)
        for s in range(0, n, pos_chunk):
            e_ = min(n, s + pos_chunk)
            u = torch.randn((e_ - s, h.shape[1]), generator=gen, device=dv)
            u = u / u.norm(dim=-1, keepdim=True)
            delta[s:e_] = float(alpha) * u * d0n[s:e_]
        return R2._apply(resid, sel, h, delta, layer, stats)

    return fn


def _rspare_edit(ops, R2, R9C, layer: int, k: int, M: int, mask, exclude, mu_l, cls, fo, tau: float, JJ, norms, *, seed: int = 0, stats=None,
                 pst=None, pos_chunk: int = 512, rm_chunk: int = 128):
    """random-spare control of the readout-safe rule: at each position, as many of the standard top-k atoms as the rule would spare
    (candidates among the first k whose atom has cosine >= tau with an intact top-10 next token's atom, R9C._bad_u) are spared, chosen
    at random among the first k, and the first k unspared candidates by rank are reset (backfill from ranks k+1 to 2k); M unused"""
    import torch

    def fn(resid):
        if resid.shape[1] != mask.shape[1] or not bool(mask.any()):
            return resid
        dv = resid.device
        gen = torch.Generator(device=dv).manual_seed(int(seed))
        sel, h, mu = R2._gather_h_mu(resid, mask, mu_l, cls, fo)
        exa = exclude.to(dv)[sel[:, 0], sel[:, 1]]
        n = h.shape[0]
        M2 = 2 * k
        cand = torch.empty(n, M2, dtype=torch.long, device=dv)
        for s_ in range(0, n, pos_chunk):
            e_ = min(n, s_ + pos_chunk)
            z = ops.readout(h[s_:e_], layer)
            z[:, ~ops.valid] = float("-inf")
            z.scatter_(1, exa[s_:e_], float("-inf"))
            cand[s_:e_] = z.topk(M2, dim=-1).indices
            del z
        n_sp = R9C._bad_u(ops, cand[:, :k].contiguous(), exa, tau, JJ, norms).sum(-1)
        perm_rank = torch.rand(n, k, generator=gen, device=dv).argsort(-1).argsort(-1)
        badr = torch.zeros(n, M2, dtype=torch.bool, device=dv)
        badr[:, :k] = perm_rank < n_sp[:, None]
        rank = torch.arange(M2, device=dv).expand(n, M2)
        pick = torch.where(badr, rank + M2, rank).topk(k, dim=-1, largest=False).indices
        ids = cand.gather(1, pick)
        delta = R9C._span_u(ops, layer, h - mu, ids, None, rm_chunk)
        if pst is not None:
            r_ = pst.setdefault(int(layer), [0.0, 0.0, 0.0, 0.0, 0.0])
            r_[0] += n
            r_[1] += n * k
            r_[3] += float(n_sp.sum())
        return R2._apply(resid, sel, h, delta, layer, stats)

    return fn


def search_step(pts: dict, tgt: float, sign: int, xmin: int, xmax: int, tried) -> tuple:
    """Run 25's integer search, one step: pts {x: value} (evaluated points and anchors), value increasing in x for sign +1 and decreasing
    for sign -1; returns (next x, None) or (None, reason to stop). Before the target is bracketed: a secant step from the two nearest
    points on the open side (no slope: x1.3 + 2 up, /1.3 - 2 down), at most x1.6 + 2 and +-12; once bracketed: linear interpolation inside
    the bracket (the midpoint when that value was tried); stops when the bracket is one step wide or the bound is reached"""
    def g(v):
        return sign * (v - tgt)

    lo = max([p for p, v in pts.items() if g(v) < 0], default=None)
    hi = min([p for p, v in pts.items() if g(v) > 0], default=None)
    if lo is not None and hi is not None and lo < hi:
        if hi - lo <= 1:
            return None, "bracket one step wide"
        glo, ghi = g(pts[lo]), g(pts[hi])
        nx = int(round(lo + (0.0 - glo) / max(ghi - glo, 1e-9) * (hi - lo)))
        nx = int(min(max(nx, lo + 1), hi - 1))
        if nx in tried:
            nx = (lo + hi) // 2
        if nx in tried:
            return None, "no untried value inside the bracket"
        return nx, None
    if lo is not None and (hi is None or lo > hi):  # every point below the target: go up
        if lo >= xmax:
            return None, "target not reachable (upper bound)"
        ps = sorted(p for p, v in pts.items() if g(v) < 0)
        step = None
        if len(ps) >= 2:
            p1, p2 = ps[-2], ps[-1]
            sl = (g(pts[p2]) - g(pts[p1])) / max(p2 - p1, 1e-9)
            if sl > 0:
                step = (0.0 - g(pts[p2])) / sl
        nx = int(round(lo + step)) if step is not None else int(round(lo * 1.3 + 2))
        nx = int(min(nx, lo * 1.6 + 2, lo + 12, xmax))
        nx = max(nx, lo + 1)
    elif hi is not None:  # every point above the target: go down
        if hi <= xmin:
            return None, "target not reachable (lower bound)"
        ps = sorted(p for p, v in pts.items() if g(v) > 0)
        step = None
        if len(ps) >= 2:
            p1, p2 = ps[0], ps[1]
            sl = (g(pts[p2]) - g(pts[p1])) / max(p2 - p1, 1e-9)
            if sl > 0:
                step = (0.0 - g(pts[p1])) / sl
        nx = int(round(hi + step)) if step is not None else int(round(hi / 1.3 - 2))
        nx = int(max(nx, hi / 1.6 - 2, hi - 12, xmin))
        nx = min(nx, hi - 1)
    else:
        return None, "no point on either side"
    if nx in tried:
        return None, "repeat"
    return nx, None


def _rsrand_edit(ops, R2, R9C, layer: int, k: int, P: int, n_sp: int, mask, exclude, mu_l, cls, fo, *, seed: int = 0, stats=None, pst=None,
                 pos_chunk: int = 512, rm_chunk: int = 128):
    """Run 25's KL-matched random spare: the candidates ranked as plain J ranks them (lens readout over the valid vocabulary, the intact
    top-10 next tokens excluded); n_sp of the top P are spared at random (the first n_sp of a seeded random order of the P slots, nested in
    n_sp) and the first k unspared candidates by rank are reset (backfill from rank P + 1 when n_sp > P - k). n_sp 0 is plain J.
    pst[layer]: positions, atoms used, 0, standard top-k atoms spared, depth (1 + readout rank of the last atom used), as R9C._pst9c reads"""
    import torch

    n_sp = int(min(max(n_sp, 0), P))

    def fn(resid):
        if resid.shape[1] != mask.shape[1] or not bool(mask.any()):
            return resid
        dv = resid.device
        gen = torch.Generator(device=dv).manual_seed(int(seed))
        sel, h, mu = R2._gather_h_mu(resid, mask, mu_l, cls, fo)
        exa = exclude.to(dv)[sel[:, 0], sel[:, 1]]
        n = h.shape[0]
        M2 = P + k
        cand = torch.empty(n, M2, dtype=torch.long, device=dv)
        for s_ in range(0, n, pos_chunk):
            e_ = min(n, s_ + pos_chunk)
            z = ops.readout(h[s_:e_], layer)
            z[:, ~ops.valid] = float("-inf")
            z.scatter_(1, exa[s_:e_], float("-inf"))
            cand[s_:e_] = z.topk(M2, dim=-1).indices
            del z
        perm_rank = torch.rand(n, P, generator=gen, device=dv).argsort(-1).argsort(-1)
        spared = torch.zeros(n, M2, dtype=torch.bool, device=dv)
        spared[:, :P] = perm_rank < n_sp
        rank = torch.arange(M2, device=dv).expand(n, M2)
        pick = torch.where(spared, rank + M2, rank).topk(k, dim=-1, largest=False).indices
        ids = cand.gather(1, pick)
        delta = R9C._span_u(ops, layer, h - mu, ids, None, rm_chunk)
        if pst is not None:
            r_ = pst.setdefault(int(layer), [0.0, 0.0, 0.0, 0.0, 0.0])
            r_[0] += n
            r_[1] += n * k
            r_[3] += float(spared[:, :k].sum())
            r_[4] += float((pick + 1).max(-1).values.sum())
        return R2._apply(resid, sel, h, delta, layer, stats)

    return fn


def _rsnb_edit(ops, R2, R9C, layer: int, k: int, M: int, mask, exclude, mu_l, cls, fo, tau: float, JJ, norms, *, stats=None, pst=None,
               pos_chunk: int = 128, rm_chunk: int = 128, sc: int = 1024):
    """Run 25 K6, the neighbours-only lesion: readout-safe's own selection (R9C._rs_edit_u's candidates, bad mask and pick), and ONLY the
    atoms it spares are reset: the bad candidates ranked above the last good atom it uses, or every bad candidate among the M when fewer than
    k good ones survive. pst[layer]: positions, atoms reset, positions with none reset, 0, depth (1 + rank of the last atom readout-safe uses)"""
    import torch

    def fn(resid):
        if resid.shape[1] != mask.shape[1] or not bool(mask.any()):
            return resid
        dv = resid.device
        sel, h, mu = R2._gather_h_mu(resid, mask, mu_l, cls, fo)
        exa = exclude.to(dv)[sel[:, 0], sel[:, 1]]
        n = h.shape[0]
        delta = torch.zeros_like(h)
        rec = [0.0, 0.0, 0.0, 0.0, 0.0]
        for a0 in range(0, n, sc):
            a1 = min(n, a0 + sc)
            m = a1 - a0
            cand = torch.empty(m, M, dtype=torch.long, device=dv)
            for s in range(a0, a1, pos_chunk):
                e_ = min(a1, s + pos_chunk)
                z = ops.readout(h[s:e_], layer)
                z[:, ~ops.valid] = float("-inf")
                z.scatter_(1, exa[s:e_], float("-inf"))
                cand[s - a0 : e_ - a0] = z.topk(M, dim=-1).indices
                del z
            bad = R9C._bad_u(ops, cand, exa[a0:a1], tau, JJ, norms)
            rank = torch.arange(M, device=dv).expand(m, M)
            pick = torch.where(bad, rank + M, rank).topk(k, dim=-1, largest=False).indices
            ok = ~bad.gather(1, pick)
            depth = ((pick + 1) * ok).max(-1).values
            depth = torch.where(ok.sum(-1) < k, torch.full_like(depth, M), depth)
            spare = bad & (rank < depth[:, None])
            cnt = spare.sum(-1)
            W = int(cnt.max()) if m else 0
            if W > 0:
                order = torch.where(spare, rank, rank + M).argsort(-1)[:, :W]
                ids = cand.gather(1, order)
                okw = spare.gather(1, order)
                delta[a0:a1] = R9C._span_u(ops, layer, h[a0:a1] - mu[a0:a1], ids, okw, rm_chunk)
                del order, ids, okw
            if pst is not None:
                rec[0] += m
                rec[1] += float(cnt.sum())
                rec[2] += float((cnt == 0).sum())
                rec[4] += float(depth.float().sum())
            del cand, bad, rank, pick, ok, spare
        if pst is not None:
            r = pst.setdefault(int(layer), [0.0, 0.0, 0.0, 0.0, 0.0])
            for i_ in range(5):
                r[i_] += rec[i_]
        return R2._apply(resid, sel, h, delta, layer, stats)

    return fn


def _run20(model_key: str, stage: str, cfg: dict, hf_vol, res_vol, preloaded=None) -> dict:
    import numpy as np
    import torch
    import transformers
    from jsp import tasks as T
    from jsp.ctx import token_batches
    from jsp.exps import common as C
    from jsp.exps import stage2 as S2
    from jsp.lens import LensOps
    from jsp.lm import LM, Batch

    R2, R4, R5, R9C, R9D, LLOP = _mods()
    t_start = time.time()
    spec = R2.MODELS[model_key]
    smoke = stage == "smoke"
    tag = str(cfg.get("tag", ""))
    t_max = float(cfg.get("t_max", 1620))
    t_hard = float(cfg.get("t_hard", t_max + 120))
    parts = str(cfg.get("parts", "BC"))
    order = ORDER_B if parts == "B" else (ORDER_C if parts == "C" else ORDER_BC)
    arms = [dict(SPEC[n]) for n in order if set(SPEC[n]["parts"]) & set(parts) and (not cfg.get("arms") or n in cfg["arms"])]
    out_path = Path(PATHS["results"]) / "lw600" / "run44" / model_key / f"{stage}{tag}" / "results.json"
    log_lines: list = []

    def log(msg: str) -> None:
        line = f"[{time.time() - t_start:7.1f}s] {msg}"
        print(line, flush=True)
        log_lines.append(line)

    for v_ in (hf_vol, res_vol):
        try:
            v_.reload()
        except Exception as e:  # noqa: BLE001
            print(f"volume reload skipped: {e!r}", flush=True)
    wd = None
    if cfg.get("load_kill") and not preloaded:  # budget watchdog: end the container if loading the model and the lens takes longer than load_kill seconds
        import threading

        def _kill():
            print(f"load watchdog: model load exceeded {cfg['load_kill']}s, exiting", flush=True)
            os._exit(3)

        wd = threading.Timer(float(cfg["load_kill"]), _kill)
        wd.daemon = True
        wd.start()
    if preloaded:  # the model and lens loaded by run24_probe's N1/N2 block in this container
        lm = preloaded["lm"]
        lens, lens_rev = preloaded["lens"]
    else:
        lm = LM(spec["model_id"])
        lens, lens_rev = R2._load_lens(*spec["jlens"])
    if wd is not None:
        wd.cancel()
    t_load = time.time() - t_start
    if list(spec["band"]) != BANDS["29-59"]:
        raise RuntimeError(f"unexpected band {spec['band']}")
    lens_layers = sorted(int(l) for l in lens.jacobians)
    if any(l not in lens_layers for l in LAYERS):
        raise RuntimeError(f"lens has no Jacobian at layers {[l for l in LAYERS if l not in lens_layers]}")
    ops = LensOps(lm, lens, cache_layers=len(LAYERS) + 2)
    dev, D = lm.device, lm.d_model
    AB = {"A": R2._single_ids(lm, ["A", " A"]), "B": R2._single_ids(lm, ["B", " B"])}
    ABI = sorted(set(AB["A"]) | set(AB["B"]))
    L4 = {c_: R2._single_ids(lm, [c_, " " + c_]) for c_ in "ABCD"}
    L4ALL = sorted(set().union(*L4.values()))
    YES, NO = R2._single_ids(lm, R2.YES_WORDS), R2._single_ids(lm, R2.NO_WORDS)
    eos = {int(lm.tok.eos_token_id), int(T.eot_token_id(lm))}
    pad_id = int(lm.tok.pad_token_id)
    final = lm.n_layers - 1
    tok = lm.tok
    dec_all = tok.batch_decode([[i] for i in range(len(tok))])
    NL_IDS = [i for i, s in enumerate(dec_all) if "\n" in s and not s.strip()]
    THINK_ID = int(tok.convert_tokens_to_ids("<think>"))
    del dec_all
    try:
        from wordfreq import zipf_frequency
    except Exception as e:  # noqa: BLE001
        zipf_frequency = None
        print(f"wordfreq unavailable: {e!r}", flush=True)
    ZC: dict = {}

    def zipf(w: str):
        if not w or zipf_frequency is None:
            return None
        if w not in ZC:
            ZC[w] = float(zipf_frequency(w, "en"))
        return ZC[w]

    result = {"lw600": "run44_probe", "kl_search": {}, "preloaded": bool(preloaded), "model_key": model_key, "model_id": spec["model_id"], "lens_rev": lens_rev, "bands": BANDS, "stage": stage,
              "tag": tag, "cfg": {k_: v for k_, v in cfg.items() if k_ not in ("hard", "keep_items")}, "hard": [[int(i), str(w)] for i, w in cfg.get("hard", [])],
              "t_max": t_max, "t_hard": t_hard, "parts": parts, "arms": [a["name"] for a in arms], "arm_specs": {a["name"]: a for a in arms},
              "d_model": int(D), "n_layers": int(lm.n_layers), "load_s": t_load, "nl_ids": len(NL_IDS), "think_id": THINK_ID,
              "templates": {"STATE_Q": STATE_Q, "CUE_Q": CUE_Q, "REC_Q": REC_Q, "BR_Q": BR_Q, "BRN_Q": BRN_Q},
              "anomia": {}, "th": {}, "removed": {}, "seconds": {}, "text": {}, "ll": {}, "match": {}, "exempt": {}, "skipped": [], "log": log_lines,
              "reads": {n: READS.get(n, C_SETS) for n in [a["name"] for a in arms]}, "harness": "run20c_chatmu",
              "wordfreq": zipf_frequency is not None, "versions": {"torch": torch.__version__, "transformers": transformers.__version__}}

    def save() -> None:
        result["wall_s"] = time.time() - t_start
        result["usd_est"] = result["wall_s"] / 3600 * H100_USD_PER_HOUR
        R2._save_json(out_path, result)
        try:
            res_vol.commit()
        except Exception as e:  # noqa: BLE001
            print(f"res_vol.commit failed: {e!r}", flush=True)

    def class_means(prompts, fold, mt, mr, layers):
        """Pass 1 of run_multimodel_jabl.run_set (as Runs 1 to 19a), at every layer of LAYERS"""
        acc = {l: torch.zeros(6, D, dtype=torch.float64, device=dev) for l in layers}
        cnt = torch.zeros(6, dtype=torch.float64, device=dev)
        for idx in token_batches(lm, prompts, max_tokens=mt, max_rows=mr):
            b = lm.encode([prompts[i] for i in idx])
            attn = b.attn.bool()
            cls = R2._position_classes(attn)
            W = R2._class_onehot(cls, torch.as_tensor(np.asarray(fold)[idx], device=dev))
            cnt += W.sum((0, 1)).double()
            lm.run(b, edits=[(l, R2._class_observer(l, W, acc)) for l in layers])
            del b
        if bool((cnt <= 0).any()):
            raise RuntimeError(f"empty position class: {cnt.tolist()}")
        return {l: (s / cnt[:, None]).float().reshape(2, 3, -1) for l, s in acc.items()}

    # ---------------------------------------------------------------- the 300 texts, raw and chat-wrapped, and their class means
    TX = R4.TEXT
    pool_tasks = json.load(open(PATHS["pool"]))["tasks"]
    cand = [i for i, t in enumerate(pool_tasks) if t["split"] == "test" and 8 <= (t.get("n_tokens") or 0) <= TX["max_tok"]]
    pick = sorted(np.random.default_rng(TX["seed"]).choice(cand, min(TX["n"], len(cand)), replace=False).tolist())
    if smoke:
        pick = pick[: int(cfg.get("text_smoke_n", TEXT_SMOKE_N))]
    tt = [pool_tasks[i]["text"] for i in pick]
    tc = [lm.chat(t) for t in tt]
    MU = {}
    mu_keys = sorted({a["mu"] for a in arms if a.get("mu")}) or ["chat"]
    mu_layers = sorted({l for a in arms if a.get("band") for l in BANDS[a["band"]]}) or list(LAYERS)
    for key, texts in (("raw", tt), ("chat", tc)):
        if key not in mu_keys:
            continue
        m_ = class_means(texts, np.arange(len(texts)) % 2, TX["mt"], TX["mr"], mu_layers)
        MU[key] = {l: v.mean(0, keepdim=True).expand(2, 3, D).contiguous() for l, v in m_.items()}
        del m_
    result["means"] = {"n_texts": len(pick), "chat_example": tc[0][-160:], "layers": [mu_layers[0], mu_layers[-1]], "kinds": mu_keys}
    log(f"{'preloaded' if preloaded else 'loaded'} {model_key} lens {lens_rev} ({t_load:.0f}s), d_model {D}, stage {stage}{tag}, parts {parts}; means "
        f"{mu_keys} of {len(pick)} texts, layers {mu_layers[0]}-{mu_layers[-1]}; arms {[a['name'] for a in arms]}")

    # ---------------------------------------------------------------- text groups and clean references (raw and chat-wrapped, sub + rest)
    TS = {"prompts": tt, "fold": np.arange(len(tt)) % 2}
    sub_ix = list(range(0, len(tt), 3))
    rest_ix = [i for i in range(len(tt)) if i % 3 != 0]
    TXT = {"sub": tt, "rest": tt, "csub": tc, "crest": tc}
    TB, TREF = {}, {}
    t0 = time.time()
    for part, ix in [x for x in (("sub", sub_ix), ("rest", rest_ix), ("csub", sub_ix), ("crest", rest_ix)) if x[0] in cfg.get("text_parts", ["csub"])]:
        src = TXT[part]
        TB[part] = [[ix[j] for j in bidx] for bidx in token_batches(lm, [src[i] for i in ix], max_tokens=TX["mt"], max_rows=TX["mr"])]
        TREF[part] = []
        for rows in TB[part]:
            b = lm.encode([src[i] for i in rows])
            h = lm.run(b, capture=[final]).acts[final]
            ex = C.clean_top_tokens(lm, b, R2.EK)
            TREF[part].append({"h": h.cpu(), "ex": ex.cpu()})
            del b, h, ex
    torch.cuda.empty_cache()
    result["text_meta"] = {"n": len(tt), "n_sub": len(sub_ix), "n_rest": len(rest_ix), "n_batches": {p: len(v) for p, v in TB.items()},
                           "seconds": time.time() - t0}
    log(f"text references: {len(sub_ix)} sub + {len(rest_ix)} rest texts, raw and chat-wrapped ({time.time()-t0:.0f}s)")
    save()

    # ---------------------------------------------------------------- B. naming battery (Run 19a's sets without the facts sets)
    items: list = []
    aset: dict = {}
    if "B" in parts:
        items = json.load(open(PATHS["items"]))["items"]
        fic = json.load(open(PATHS["fict"]))["items"]
        hard = result["hard"]
        idx_run = R5.smoke_idx(len(items)) if smoke else list(range(len(items)))
        if smoke:
            fic = fic[::10]
            hard = hard[:6]
        b5 = R5.build_sets(lm, R2, items, idx_run, AB)
        aset = {"a_name": b5["name"], "a_recog": b5["recog"], "a_prop": b5["prop"]}
        hp, hr = [], []
        for p_, (i, w) in enumerate(hard):
            it = items[i]
            for order in (0, 1):
                x, y = (it["name"], w) if order == 0 else (w, it["name"])
                hp.append(lm.chat(R5.RECOG_Q.format(desc=it["desc"], x=x, y=y)))
                hr.append({"item": i, "pos": p_, "order": order, "foil": w})
        if hp:
            aset["hard"] = {"prompts": hp, "rows": hr, "fold": [r["pos"] % 2 for r in hr], "read": "ab"}
        ents = [("real", i, items[i]["desc"]) for i in idx_run] + [("fic", j, f["desc"]) for j, f in enumerate(fic)]
        fp, fr = [], []
        for p_, (kind, j, d_) in enumerate(ents):
            for order in (0, 1):
                fp.append(lm.chat(R5.KNOW_Q.format(desc=d_, opts=R5.KNOW_OPTS[order])))
                fr.append({"kind": kind, "idx": j, "pos": p_, "order": order})
        aset["fok"] = {"prompts": fp, "rows": fr, "fold": [r["pos"] % 2 for r in fr], "read": "ab"}
        # ---- Run 44 readers
        HD = {int(i_): str(w_) for i_, w_ in result["hard"]}  # Run 20 B's full hard-foil list (also in smoke)
        gold_of = {i_: R2._first_ids(lm, items[i_]["accept"]) for i_ in idx_run}
        foil_of = {i_: R2._first_ids(lm, items[i_]["foil_forms"]) for i_ in idx_run}
        hard_of = {i_: R2._first_ids(lm, [HD[i_]]) for i_ in idx_run if i_ in HD}
        O4 = {i_: opts4(i_, items, HD) for i_ in idx_run}
        result["opts4"] = {str(i_): {"opts": v[0], "third": v[1]} for i_, v in O4.items()}
        n_sets = {k_: ([], []) for k_ in ("w2", "w2h", "w4", "l4", "ver")}
        for p_, i_ in enumerate(idx_run):
            it = items[i_]
            nm_, fl_ = it["name"], it["foil_name"]
            for order in (0, 1):
                x, y = (nm_, fl_) if order == 0 else (fl_, nm_)
                n_sets["w2"][0].append(lm.chat(W2_Q.format(desc=it["desc"], x=x, y=y)))
                n_sets["w2"][1].append({"item": i_, "pos": p_, "order": order, "opts": [x, y], "foil": fl_})
            if i_ in HD:
                for order in (0, 1):
                    x, y = (nm_, HD[i_]) if order == 0 else (HD[i_], nm_)
                    n_sets["w2h"][0].append(lm.chat(W2_Q.format(desc=it["desc"], x=x, y=y)))
                    n_sets["w2h"][1].append({"item": i_, "pos": p_, "order": order, "opts": [x, y], "foil": HD[i_]})
            for r_ in range(4):
                o_ = rot4(O4[i_][0], r_)
                n_sets["w4"][0].append(lm.chat(W4_Q.format(desc=it["desc"], a=o_[0], b=o_[1], c=o_[2], d=o_[3])))
                n_sets["w4"][1].append({"item": i_, "pos": p_, "rot": r_, "opts": o_, "name_at": r_})
                n_sets["l4"][0].append(lm.chat(L4_Q.format(desc=it["desc"], a=o_[0], b=o_[1], c=o_[2], d=o_[3])))
                n_sets["l4"][1].append({"item": i_, "pos": p_, "rot": r_, "opts": o_, "name_at": r_})
            for kind, x in [("name", nm_), ("foil", fl_)] + ([("hard", HD[i_])] if i_ in HD else []):
                n_sets["ver"][0].append(lm.chat(VER44_Q.format(x=x, desc=it["desc"])))
                n_sets["ver"][1].append({"item": i_, "pos": p_, "kind": kind, "x": x})
        for sn_, (pp_, rr_) in n_sets.items():
            S_ = {"prompts": pp_, "rows": rr_, "fold": [r["pos"] % 2 for r in rr_],
                  "read": {"w2": "name", "w2h": "name", "w4": "name", "l4": "abcd", "ver": "yn"}[sn_]}
            if sn_ in W_SETS:
                S_["gold"] = [gold_of[r["item"]] for r in rr_]
                S_["prot_foil"] = [hard_of[r["item"]] if sn_ == "w2h" else foil_of[r["item"]] for r in rr_]
            aset[sn_] = S_
        keep_items = set(int(i) for i in cfg["keep_items"]) if cfg.get("keep_items") is not None else set(int(i) for i in idx_run)
        for sn, S in aset.items():
            if sn == "fok":
                S["les_idx"] = [j for j, r in enumerate(S["rows"]) if r["kind"] == "fic" or int(r["idx"]) in keep_items]
            elif sn == "hard":
                S["les_idx"] = list(range(len(S["prompts"])))
            else:
                S["les_idx"] = [j for j, r in enumerate(S["rows"]) if int(r["item"]) in keep_items]
            S["max_new"] = NAME_MAX if sn in GEN_SETS else 1
            result["anomia"][sn] = {"read": S["read"], "rows": S["rows"], "conds": {}, "example": S["prompts"][0][-300:], "les_idx": S["les_idx"],
                                    "prompts": S["prompts"]}
        result["items"] = {"sha256": R5.items_sha(PATHS["items"]), "idx_run": idx_run, "fict_sha256": R5.items_sha(PATHS["fict"]), "n_fict": len(fic),
                           "keep_items": sorted(keep_items)}
        log("B sets (lesion arms / clean) " + ", ".join(f"{sn} {len(S['les_idx'])}/{len(S['prompts'])}" for sn, S in aset.items()))
        # description positions (N6): the tokens overlapping the last case-insensitive occurrence of the item's description in each prompt
        miss_b = {}
        for sn, S in aset.items():
            dp = []
            for i_, p_ in enumerate(S["prompts"]):
                rw = S["rows"][i_]
                d_ = (fic[rw["idx"]]["desc"] if rw.get("kind") == "fic" else items[rw["idx"]]["desc"]) if sn == "fok" else items[rw["item"]]["desc"]
                b_ = lm.encode([p_], offsets=True)
                s0 = b_.texts[0].lower().rfind(d_.lower())
                dp.append([t for t, (cs, ce) in enumerate(b_.offsets[0]) if s0 >= 0 and ce > cs and ce > s0 and cs < s0 + len(d_)])
            S["desc_pos"] = dp
            miss_b[sn] = sum(1 for x in dp if not x)
            result["anomia"][sn]["desc_pos"] = dp
        result["desc_pos_missing_B"] = miss_b
        log(f"description positions in the naming prompts: missing {miss_b}")

    # ---------------------------------------------------------------- C. two-step battery (Run 16's kept items, chat format)
    tset: dict = {}
    th: list = []
    if "C" in parts:
        DATA = json.load(open(PATHS["th"]))
        keep_ids = json.load(open(PATHS["th_keep"]))["ids"]
        byid = {it["id"]: it for it in DATA["items"]}
        th = [byid[i] for i in keep_ids if i in byid and byid[i]["task"] in TH_TASKS]
        if smoke:
            th = [it for t in TH_TASKS for it in [x for x in th if x["task"] == t][: int(cfg.get("smoke_th", SMOKE_TH_PER_TASK))]]
        if not cfg.get("th_all"):  # Run 23's 103 bridge items with a hop2 version; th_all keeps Run 20 C's whole battery (N8)
            th = [it for it in th if it["task"] in BRIDGE_TASKS and it.get("bridge") and hop2_q(it["q"], it["bridge_desc"], it.get("bridge_disp", it["bridge"]))[0]]

        def firsts(phrases):
            """R2._first_ids of the phrases' first words, whitespace-only tokens dropped (Run 16's first_ids)"""
            ws_ = [str(p).split()[0] for p in phrases if p and str(p).split()]
            return [t for t in R2._first_ids(lm, ws_) if tok.decode([t]).strip()]

        info = []
        for n_, it in enumerate(th):
            gold = firsts([it["answer"], it.get("answer_disp", it["answer"])] + list(it["accept"]))
            foil = firsts([it["foil"]])
            sh = set(gold) & set(foil)
            r_ = {"item": n_, "id": it["id"], "task": it["task"], "gold_ids": [g for g in gold if g not in sh], "foil_ids": [f for f in foil if f not in sh],
                  "n_words": max(1, len(words(it["answer"]))), "cue": cue_of(it["answer"].split()[0])}
            if it.get("bridge") and it["task"] in BRIDGE_TASKS:
                bg = firsts([it["bridge"], it.get("bridge_disp", it["bridge"])] + list(it.get("bridge_accept", [])))
                bf = firsts([it["bridge_foil"]])
                sh = set(bg) & set(bf)
                r_.update({"br_gold_ids": [g for g in bg if g not in sh], "br_foil_ids": [f for f in bf if f not in sh],
                           "br_n_words": max(1, len(words(it["bridge"])))})
            info.append(r_)

        def gset(prompts, rws, gk, fk, nk):
            return {"prompts": prompts, "rows": rws, "fold": [r["item"] % 2 for r in rws], "read": "state", "max_new": STATE_MAX,
                    "gold": [info[r["item"]][gk] for r in rws], "foil": [info[r["item"]][fk] for r in rws], "nw": [info[r["item"]][nk] for r in rws],
                    "les_idx": list(range(len(prompts)))}

        allr = list(range(len(th)))
        tset["th_state"] = gset([lm.chat(STATE_Q.format(q=th[n_]["q"])) for n_ in allr], [{"item": n_} for n_ in allr], "gold_ids", "foil_ids", "n_words")
        cue_r = [n_ for n_ in allr if info[n_]["cue"]]
        tset["th_cue"] = gset([lm.chat(CUE_Q.format(q=th[n_]["q"], cue=info[n_]["cue"])) for n_ in cue_r],
                              [{"item": n_, "cue": info[n_]["cue"]} for n_ in cue_r], "gold_ids", "foil_ids", "n_words")
        br_r = [n_ for n_ in allr if "br_gold_ids" in info[n_]]
        tset["th_brname"] = gset([lm.chat(BRN_Q.format(desc=th[n_]["bridge_desc"])) for n_ in br_r], [{"item": n_} for n_ in br_r],
                                 "br_gold_ids", "br_foil_ids", "br_n_words")
        if cfg.get("prod_raw"):
            tset["th_prod"] = gset([th[n_]["prompt"] for n_ in allr], [{"item": n_} for n_ in allr], "gold_ids", "foil_ids", "n_words")
        abp, abr, bbp, bbr = [], [], [], []
        for n_, it in enumerate(th):
            g, f = it.get("answer_disp", it["answer"]), it["foil"]
            for order in (0, 1):
                x, y = (g, f) if order == 0 else (f, g)
                abp.append(lm.chat(REC_Q.format(q=it["q"], x=x, y=y)))
                abr.append({"item": n_, "pos": n_, "order": order})
            if "br_gold_ids" in info[n_]:
                bg, bf = it.get("bridge_disp", it["bridge"]), it["bridge_foil"]
                for order in (0, 1):
                    x, y = (bg, bf) if order == 0 else (bf, bg)
                    bbp.append(lm.chat(BR_Q.format(desc=it["bridge_desc"], x=x, y=y)))
                    bbr.append({"item": n_, "pos": n_, "order": order})
        tset["th_ab"] = {"prompts": abp, "rows": abr, "fold": [r["item"] % 2 for r in abr], "read": "ab", "max_new": 1, "les_idx": list(range(len(abp)))}
        tset["th_brab"] = {"prompts": bbp, "rows": bbr, "fold": [r["item"] % 2 for r in bbr], "read": "ab", "max_new": 1, "les_idx": list(range(len(bbp)))}
        vp, vr = [], []
        for n_, it in enumerate(th):
            for kind, x in (("gold", it.get("answer_disp", it["answer"])), ("foil", it["foil"])):
                vp.append(lm.chat(VER_Q.format(q=it["q"], x=x)))
                vr.append({"item": n_, "kind": kind})
        tset["th_ver"] = {"prompts": vp, "rows": vr, "fold": [r["item"] % 2 for r in vr], "read": "yn", "max_new": 1, "les_idx": list(range(len(vp)))}
        h2, h2f, h2skip = {}, {}, []
        for n_, it in enumerate(th):
            if it["task"] not in BRIDGE_TASKS or not it.get("bridge"):
                continue
            q2, rule = hop2_q(it["q"], it["bridge_desc"], it.get("bridge_disp", it["bridge"]))
            if q2 is None:
                h2skip.append({"id": it["id"], "reason": rule})
                continue
            h2[n_] = {"q": q2, "rule": rule}
            qf, rule_f = hop2_q(it["q"], it["bridge_desc"], it["bridge_foil"])
            if qf is not None:
                h2f[n_] = {"q": qf, "rule": rule_f}
        h2r = sorted(h2)
        tset["th_h2state"] = gset([lm.chat(STATE_Q.format(q=h2[n_]["q"])) for n_ in h2r], [{"item": n_} for n_ in h2r], "gold_ids", "foil_ids", "n_words")
        hp_, hr_ = [], []
        for n_ in h2r:
            it = th[n_]
            g, f = it.get("answer_disp", it["answer"]), it["foil"]
            for order in (0, 1):
                x, y = (g, f) if order == 0 else (f, g)
                hp_.append(lm.chat(REC_Q.format(q=h2[n_]["q"], x=x, y=y)))
                hr_.append({"item": n_, "pos": n_, "order": order})
        tset["th_h2ab"] = {"prompts": hp_, "rows": hr_, "fold": [r["item"] % 2 for r in hr_], "read": "ab", "max_new": 1, "les_idx": list(range(len(hp_)))}
        hfr = sorted(h2f)
        tset["th_h2foil"] = gset([lm.chat(STATE_Q.format(q=h2f[n_]["q"])) for n_ in hfr], [{"item": n_} for n_ in hfr], "gold_ids", "foil_ids", "n_words")
        result["hop2"] = {"questions": {th[n_]["id"]: v for n_, v in h2.items()}, "foil_questions": {th[n_]["id"]: v for n_, v in h2f.items()},
                          "skipped": h2skip, "n": len(h2r), "n_by_task": {t: sum(th[n_]["task"] == t for n_ in h2r) for t in BRIDGE_TASKS}}
        hr2 = {n_: hop2red_q(th[n_]["q"], th[n_]["bridge_desc"], th[n_].get("bridge_disp", th[n_]["bridge"])) for n_ in h2r}
        hrr = [n_ for n_ in h2r if hr2[n_]]
        tset["th_h2red"] = gset([lm.chat(STATE_Q.format(q=hr2[n_])) for n_ in hrr], [{"item": n_} for n_ in hrr], "gold_ids", "foil_ids", "n_words")
        rp_, rr_ = [], []
        for n_ in hrr:
            it = th[n_]
            g, f = it.get("answer_disp", it["answer"]), it["foil"]
            for order in (0, 1):
                x, y = (g, f) if order == 0 else (f, g)
                rp_.append(lm.chat(REC_Q.format(q=hr2[n_], x=x, y=y)))
                rr_.append({"item": n_, "pos": n_, "order": order})
        tset["th_h2redab"] = {"prompts": rp_, "rows": rr_, "fold": [r["item"] % 2 for r in rr_], "read": "ab", "max_new": 1, "les_idx": list(range(len(rp_)))}
        result["hop2"]["red_questions"] = {th[n_]["id"]: hr2[n_] for n_ in hrr}
        hl = {n_: hop2len_q(th[n_]["q"], th[n_]["bridge_desc"], th[n_].get("bridge_disp", th[n_]["bridge"])) for n_ in h2r}
        hlr = [n_ for n_ in h2r if hl[n_]]
        tset["th_h2len"] = gset([lm.chat(STATE_Q.format(q=hl[n_])) for n_ in hlr], [{"item": n_} for n_ in hlr], "gold_ids", "foil_ids", "n_words")
        result["hop2"]["len_questions"] = {th[n_]["id"]: hl[n_] for n_ in hlr}
        log(f"hop2: {len(h2r)} items ({result['hop2']['n_by_task']}), {len(h2skip)} skipped (description not in the question); e.g. "
            + "; ".join(h2[n_]["q"] for n_ in h2r[:2]))
        n_desc_miss = {}
        for sn in DESC_SETS:
            S = tset.get(sn)
            if not S:
                continue
            dp = []
            for i, p_ in enumerate(S["prompts"]):
                it = th[S["rows"][i]["item"]]
                if not it.get("bridge_desc"):
                    dp.append([])
                    continue
                b_ = lm.encode([p_], offsets=True)
                txt = b_.texts[0]
                s0 = txt.lower().rfind(it["bridge_desc"].lower())
                dp.append([t for t, (cs, ce) in enumerate(b_.offsets[0]) if s0 >= 0 and ce > cs and ce > s0 and cs < s0 + len(it["bridge_desc"])])
            S["desc_pos"] = dp
            n_desc_miss[sn] = sum(1 for i, x in enumerate(dp) if not x and th[S["rows"][i]["item"]].get("bridge_desc"))
        result["desc_pos_missing"] = n_desc_miss
        for sn, S in tset.items():
            result["th"][sn] = {"read": S["read"], "rows": S["rows"], "conds": {}, "example": S["prompts"][0][-300:] if S["prompts"] else "",
                                "desc_pos": S.get("desc_pos")}
        result["th_items"] = {"ids": [it["id"] for it in th], "tasks": [it["task"] for it in th], "info": info, "sha256": R5.items_sha(PATHS["th"]),
                              "keep_sha256": R5.items_sha(PATHS["th_keep"])}
        log(f"C sets ({len(th)} items) " + ", ".join(f"{sn} {len(S['prompts'])}" for sn, S in tset.items()))
    save()

    # ---------------------------------------------------------------- rotations (dis, kept on the CPU), J J^T (rs)
    QROT: dict = {}

    def qrot(layers, seed=0):
        for l in layers:
            if (seed, l) not in QROT:
                QROT[(seed, l)] = R2._rotation(D, int(seed), l, dev).cpu()
        return {l: QROT[(seed, l)].to(dev) for l in layers}

    JJ: dict = {}

    def jj(l):
        if l not in JJ:
            Jm = ops.J(l).float()
            JJ[l] = (Jm @ Jm.T).contiguous()
        return JJ[l]

    # ---------------------------------------------------------------- edits
    def ci_of(bi):
        return int(bi) // 1000

    def make_edits(a, S, b, rows_idx, stream, bi, stats, exclude, Q=None, pst=None):
        attn = b.attn.bool()
        cls = R2._position_classes(attn)
        fo = torch.as_tensor(1 - np.asarray(S["fold"])[rows_idx], device=dev)
        layers = BANDS[a["band"]]
        mu_ = MU[a["mu"]]
        k = int(a["k"]) if a.get("k") is not None else None
        if a["mode"] == "dis":
            return [(l, R2._basis_edit(l, int(a["kd"]), attn, Q[l], mu_[l], cls, fo, alpha=1.0, stats=stats)) for l in layers]
        if a["mode"] == "mms":
            sd = S2._jab_seed(0, stream + 100 * list(BANDS).index(a["band"]), bi,
                              R4.code4({"mode": "matched_scaled", "k": k, "seed": 0, "band": "main", "rank": None}))
            return [(l, _mms_edit_u(ops, R2, R9C, l, k, attn, exclude, mu_[l], cls, fo, alpha=float(a["alpha"]), seed=sd, stats=stats)) for l in layers]
        if a["mode"] == "jin":
            return [(l, R9C._jin_edit_u(ops, R2, l, k, attn, exclude, mu_[l], cls, fo, stats=stats)) for l in layers]
        if a["mode"] == "jz":  # Run 44 Z: the same selection and skip rule, zero target (h <- h - P_A h)
            zmu = torch.zeros(2, 3, D, dtype=torch.float32, device=dev)
            return [(l, R9C._jin_edit_u(ops, R2, l, k, attn, exclude, zmu, cls, fo, stats=stats)) for l in layers]
        if a["mode"] == "ll":
            return LLOP.ll_edits(ops, R2, layers, k, attn, exclude, mu_, cls, fo, stats=stats, pos_chunk=512 if k <= 64 else 128)
        if a["mode"] in ("jdesc", "jxdesc"):
            dm = torch.zeros_like(attn)
            for j, i in enumerate(rows_idx):
                P_ = (S.get("desc_pos") or [[]] * (max(rows_idx) + 1))[i]
                if P_:
                    dm[j, torch.as_tensor(P_, device=attn.device)] = True
            m_ = (attn & dm) if a["mode"] == "jdesc" else (attn & ~dm)
            return [(l, R9C._jin_edit_u(ops, R2, l, k, m_, exclude, mu_[l], cls, fo, stats=stats)) for l in layers]
        if a["mode"] == "rspare":
            return [(l, _rspare_edit(ops, R2, R9C, l, k, M_RS, attn, exclude, mu_[l], cls, fo, TAU9A, jj(l), ops.atom_norms(l),
                                     seed=1009 * (ci_of(bi) + 1) + l, stats=stats, pst=pst)) for l in layers]
        if a["mode"] == "rslast":
            last = torch.zeros_like(attn)
            last[torch.arange(attn.shape[0], device=attn.device), attn.long().sum(1) - 1] = True
            out_ = []
            for l in layers:
                f1 = R9C._jin_edit_u(ops, R2, l, k, attn & ~last, exclude, mu_[l], cls, fo, stats=stats)
                f2 = R9C._rs_edit_u(ops, R2, l, k, M_RS, last, exclude, mu_[l], cls, fo, TAU9A, jj(l), ops.atom_norms(l), stats=stats, pst=pst)
                out_.append((l, (lambda f1, f2: (lambda resid: f2(f1(resid))))(f1, f2)))
            return out_
        if a["mode"] == "rsnb":  # Run 25 K6: only the atoms readout-safe spares, reset
            return [(l, _rsnb_edit(ops, R2, R9C, l, k, M_RS, attn, exclude, mu_[l], cls, fo, TAU9A, jj(l), ops.atom_norms(l), stats=stats, pst=pst))
                    for l in layers]
        if a["mode"] == "rslastx":  # Run 25 K5: rslast's rule at the last real position only in the layers a["rs_layers"], plain J elsewhere
            last = torch.zeros_like(attn)
            last[torch.arange(attn.shape[0], device=attn.device), attn.long().sum(1) - 1] = True
            out_ = []
            rsl = set(int(x) for x in a["rs_layers"])
            for l in layers:
                if l not in rsl:
                    out_.append((l, R9C._jin_edit_u(ops, R2, l, k, attn, exclude, mu_[l], cls, fo, stats=stats)))
                    continue
                f1 = R9C._jin_edit_u(ops, R2, l, k, attn & ~last, exclude, mu_[l], cls, fo, stats=stats)
                f2 = R9C._rs_edit_u(ops, R2, l, k, M_RS, last, exclude, mu_[l], cls, fo, TAU9A, jj(l), ops.atom_norms(l), stats=stats, pst=pst)
                out_.append((l, (lambda f1, f2: (lambda resid: f2(f1(resid))))(f1, f2)))
            return out_
        if a["mode"] == "rs":
            tau_ = float(a.get("tau") or TAU9A)
            return [(l, R9C._rs_edit_u(ops, R2, l, k, M_RS, attn, exclude, mu_[l], cls, fo, tau_, jj(l), ops.atom_norms(l), stats=stats, pst=pst))
                    for l in layers]
        if a["mode"] == "rsrand":
            return [(l, _rsrand_edit(ops, R2, R9C, l, k, int(a.get("pool") or RSR_POOL), int(a["n"]), attn, exclude, mu_[l], cls, fo,
                                     seed=2003 * (ci_of(bi) + 1) + l, stats=stats, pst=pst)) for l in layers]
        raise KeyError(a["mode"])

    def batch_of(live, seqs):
        L = max(len(seqs[i]) for i in live)
        ids = torch.full((len(live), L), pad_id, dtype=torch.long)
        att = torch.zeros((len(live), L), dtype=torch.long)
        for j, i in enumerate(live):
            ids[j, : len(seqs[i])] = torch.tensor(seqs[i])
            att[j, : len(seqs[i])] = 1
        return Batch(["" for _ in live], ids.to(dev), att.to(dev), att.sum(1).to(dev))

    def read0(S, i, lg):
        """step-0 readouts: Run 5's (name: gold margin; ab: z and letter mass) and the stated answer's (gold vs foil first tokens)"""
        top = int(lg.argmax())
        if S["read"] == "name":
            g = S["gold"][i]
            keep = torch.ones(lg.shape[0], dtype=torch.bool, device=lg.device)
            keep[torch.as_tensor(g, dtype=torch.long, device=lg.device)] = False
            o_ = {"margin": float(torch.logsumexp(lg[g], 0) - torch.logsumexp(lg[keep], 0)), "top": top, "top_gold": int(top in set(g))}
            pf = [t for t in (S.get("prot_foil") or [[]] * (i + 1))[i] if t not in set(g)]
            if pf:
                o_["lo_gf"] = float(torch.logsumexp(lg[g], 0) - torch.logsumexp(lg[pf], 0))
            return o_
        if S["read"] == "state":
            g, f = S["gold"][i], S["foil"][i]
            lp = lg.log_softmax(-1)
            o = {"top": top, "top_gold": int(top in set(g)), "p_nl": float(lp[NL_IDS].exp().sum()), "p_think": float(lp[THINK_ID].exp())}
            if g:
                o["rank"] = int((lg > lg[g].max()).sum()) + 1
                o["lp_gold"] = float(torch.logsumexp(lp[g], 0))
            if f:
                o["lp_foil"] = float(torch.logsumexp(lp[f], 0))
            if g and f:
                o["lodds"] = float(torch.logsumexp(lg[g], 0) - torch.logsumexp(lg[f], 0))
            return o
        if S["read"] == "yn":
            return {"y": float(torch.logsumexp(lg[YES], 0) - torch.logsumexp(lg[NO], 0)), "mass": float(lg.log_softmax(-1)[YES + NO].exp().sum()),
                    "top": top}
        if S["read"] == "abcd":
            return {"l": [float(torch.logsumexp(lg[L4[c_]], 0)) for c_ in "ABCD"], "mass": float(lg.log_softmax(-1)[L4ALL].exp().sum()), "top": top}
        la, lb = torch.logsumexp(lg[AB["A"]], 0), torch.logsumexp(lg[AB["B"]], 0)
        return {"z": float(la - lb), "mass": float(lg.log_softmax(-1)[ABI].exp().sum()), "top": top}

    EXC1: dict = {}
    R44LOG: dict = {}

    def r44_wrap(a, S, b, live, eds, ex):
        """Run 44 log at step 0, at the answer position (the final prompt position): name / foil first token in the intact top-10 (nt10,
        ft10) and, at every band layer, the number of reset atoms with cosine >= TAU9A to a name first token's atom (al)"""
        rs_ = a["mode"] == "rs"
        k_ = int(a["k"])
        pr = torch.arange(len(live), device=dev)
        pp = b.attn.long().sum(1) - 1
        exa = ex.to(dev)[pr, pp]
        gold = [list(S["gold"][i]) for i in live]
        foil = [list(S["prot_foil"][i]) for i in live]
        G = max(1, max(len(g) for g in gold))
        gp = torch.tensor([(g + [g[0]] * (G - len(g))) if g else [0] * G for g in gold], dtype=torch.long, device=dev)
        exl = exa.tolist()
        for j, i in enumerate(live):
            R44LOG[i] = {"nt10": int(any(t in exl[j] for t in gold[j])), "ft10": int(any(t in exl[j] for t in foil[j])), "al": {}, "nreset": {}}

        def wrap(l, fn):
            def w(resid):
                if resid.shape[1] == b.attn.shape[1]:
                    z, zx, ids, ok, _sp = op_select(resid[pr, pp].float(), exa, l, k_, rs_)
                    bad = R9C._bad_u(ops, ids, gp, TAU9A, jj(l), ops.atom_norms(l)) & ok
                    cnt, nr = bad.sum(-1).tolist(), ok.sum(-1).tolist()
                    for j, i in enumerate(live):
                        R44LOG[i]["al"][str(l)] = int(cnt[j]) if gold[j] else None
                        R44LOG[i]["nreset"][str(l)] = int(nr[j])
                    del z, zx, ids, ok, bad
                return fn(resid)

            return w

        return [(l, wrap(l, fn)) for l, fn in eds]

    def run_set(a, sn, S, stream, Q=None, pst=None):
        """Run 5's loop: greedy, the edit at every real position of every step, the intact top-10 recomputed each step (the step-0 one of a
        batch is the same for every arm and computed once). State readouts stop a row once its stated answer is complete (state_done)"""
        max_new = int(a.get("max_new") or S["max_new"])
        out, rem = {}, [0.0, 0]
        plist = list(range(len(S["prompts"]))) if a["mode"] == "clean" else S["les_idx"]
        if not plist:
            return out, None
        bl = [[plist[j] for j in bidx] for bidx in token_batches(lm, [S["prompts"][i] for i in plist],
                                                                     max_tokens=12000 if max_new == 1 else 8000, max_rows=64)]
        for ci, ch in enumerate(bl):
            seqs = {i: lm.encode([S["prompts"][i]]).ids[0].tolist() for i in ch}
            start = {i: len(seqs[i]) for i in ch}
            why = {i: "max" for i in ch}
            live = list(ch)
            for step in range(max_new):
                if not live:
                    break
                b = batch_of(live, seqs)
                st: dict = {}
                if a["mode"] == "clean":
                    eds = []
                else:
                    ex = None
                    if a["mode"] in EX_MODES:
                        if step == 0:
                            if (sn, ci) not in EXC1:
                                EXC1[(sn, ci)] = C.clean_top_tokens(lm, b, R2.EK).cpu()
                            ex = EXC1[(sn, ci)].to(dev)
                        else:
                            ex = C.clean_top_tokens(lm, b, R2.EK)
                    eds = make_edits(a, S, b, live, stream, ci * 1000 + step, st if step == 0 else None, ex, Q=Q, pst=pst if step == 0 else None)
                    if step == 0 and sn in LOG_SETS and a["mode"] in ("jin", "rs", "jz"):
                        eds = r44_wrap(a, S, b, live, eds, ex)
                lg, _ = lm.next_logits(b, edits=eds)
                lg = lg.float()
                if step == 0:
                    for j, i in enumerate(live):
                        out[i] = read0(S, i, lg[j])
                        if i in R44LOG:
                            out[i].update(R44LOG.pop(i))
                    if st:
                        rem[0] += float(np.mean([float(np.mean(v)) for v in st.values() if v])) * len(live)
                        rem[1] += len(live)
                nxt = lg.argmax(-1).tolist()
                still = []
                for j, i in enumerate(live):
                    if int(nxt[j]) in eos:
                        why[i] = "eos"
                        continue
                    seqs[i].append(int(nxt[j]))
                    if S["read"] == "state" and state_done(tok.decode(seqs[i][start[i]:], skip_special_tokens=True), S["nw"][i]):
                        why[i] = "done"
                        continue
                    still.append(i)
                live = still
                del b, lg
            if max_new > 1:
                for i in ch:
                    txt = tok.decode(seqs[i][start[i]:], skip_special_tokens=True)
                    if S["read"] == "state":
                        out[i].update({"text_raw": txt, "n_new": len(seqs[i]) - start[i], "stop": why[i], "zipf": zipf(parse_answer(txt)["first"])})
                    out[i]["text"] = txt.strip()
                    if S["read"] == "name" and sn == "a_name":
                        out[i]["zipf"] = zipf(R5.first_word(out[i]["text"]))
            torch.cuda.empty_cache()
        return out, (rem[0] / rem[1] if rem[1] else None)

    # ---------------------------------------------------------------- general damage on the texts
    def text_eval(a, part, Q=None):
        """per text: share of real positions whose greedy next token matches the clean pass, mean KL(clean || edited); removed norm"""
        ag, kl, rem = {}, {}, [0.0, 0]
        src = TXT[part]
        for bi, rws in enumerate(TB[part]):
            b = lm.encode([src[i] for i in rws])
            ref = TREF[part][bi]
            st: dict = {}
            eds = make_edits(a, TS, b, rws, STREAMS[part], bi, st, ref["ex"].to(dev) if a["mode"] in EX_MODES else None, Q=Q)
            he = lm.run(b, edits=eds, capture=[final]).acts[final]
            hc = ref["h"].to(dev)
            attn = b.attn.bool()
            sel = attn.nonzero(as_tuple=False)
            agree = torch.empty(sel.shape[0], dtype=torch.float32, device=dev)
            klp = torch.empty(sel.shape[0], dtype=torch.float32, device=dev)
            for s in range(0, sel.shape[0], 256):
                ss = sel[s : s + 256]
                lc = lm.unembed(hc[ss[:, 0], ss[:, 1]]).float().log_softmax(-1)
                le = lm.unembed(he[ss[:, 0], ss[:, 1]]).float().log_softmax(-1)
                agree[s : s + 256] = (lc.argmax(-1) == le.argmax(-1)).float()
                klp[s : s + 256] = (lc.exp() * (lc - le)).sum(-1)
                del lc, le
            rid = sel[:, 0]
            n_ = attn.sum(1).float()
            ag_r = torch.zeros(len(rws), device=dev).index_add_(0, rid, agree) / n_
            kl_r = torch.zeros(len(rws), device=dev).index_add_(0, rid, klp) / n_
            for j, i in enumerate(rws):
                ag[int(i)] = float(ag_r[j])
                kl[int(i)] = float(kl_r[j])
            if st:
                rem[0] += float(np.mean([float(np.mean(v)) for v in st.values() if v])) * len(rws)
                rem[1] += len(rws)
            del b, he, hc, agree, klp
        torch.cuda.empty_cache()
        return {"flip": 1 - float(np.mean(list(ag.values()))), "kl": float(np.mean(list(kl.values()))),
                "removed": (rem[0] / rem[1]) if rem[1] else None, "agree": ag, "kl_text": kl}

    def combine(rs_, rr):
        ag = {**rs_["agree"], **rr["agree"]}
        kl = {**rs_["kl_text"], **rr["kl_text"]}
        n_s, n_r = len(rs_["agree"]), len(rr["agree"])
        rem = None
        if rs_["removed"] is not None and rr["removed"] is not None:
            rem = (rs_["removed"] * n_s + rr["removed"] * n_r) / (n_s + n_r)
        return {"flip": 1 - float(np.mean(list(ag.values()))), "kl": float(np.mean(list(kl.values()))), "removed": rem, "sub_flip": rs_["flip"],
                "sub_kl": rs_["kl"], "rest_flip": rr["flip"], "rest_kl": rr["kl"], "agree": {str(i): round(v, 5) for i, v in sorted(ag.items())}}

    def text_arm(a, Q=None, pre=None):
        """flip, KL and removed norm on the 300 texts in the arm's own format (chat-wrapped for chat means, raw for raw means) and on the
        calibration subset (every third text, 100) in the other format; pre: part results already computed"""
        t0 = time.time()
        pre = pre or {}
        own = "chat" if a["mu"] == "chat" else "raw"
        oth = "raw" if own == "chat" else "chat"
        ps, pr = TEXT_FMT[own]
        out = {"own": own, own: combine(pre.get(ps) or text_eval(a, ps, Q=Q), pre.get(pr) or text_eval(a, pr, Q=Q))}
        r_ = pre.get(TEXT_FMT[oth][0]) or text_eval(a, TEXT_FMT[oth][0], Q=Q)
        out[oth] = {"flip": r_["flip"], "kl": r_["kl"], "removed": r_["removed"], "subset_only": True, "n": len(r_["agree"]),
                    "agree": {str(i): round(v, 5) for i, v in sorted(r_["agree"].items())}}
        out["seconds"] = time.time() - t0
        result["text"][a["name"]] = out
        o_ = out[own]
        log(f"text {a['name']}: {own} flip {o_['flip']:.4f} (sub {o_['sub_flip']:.4f}), kl {o_['kl']:.4f}, removed "
            + (f"{o_['removed']:.4f}" if o_["removed"] is not None else "--") + f"; {oth} subset flip {out[oth]['flip']:.4f}, kl {out[oth]['kl']:.4f} "
            f"({out['seconds']:.0f}s)")
        save()
        return out

    # ---------------------------------------------------------------- matched k: LL k (or dis k_d) to a J arm's flip, search on the subset if needed
    def match_param(a, target_arm, fmt="chat"):
        """k (ll) or k_d (dis) of arm a so that its flip on the fmt texts matches target_arm's: the start value on the calibration subset,
        then the full texts when the subset is within tolerance; otherwise a bracketing search on the subset (at most ll_evals evaluations)
        and the closest value. Returns the part results already computed (reused by text_arm)"""
        t0 = time.time()
        key = "kd" if a["mode"] == "dis" else "k"
        ps, pr = TEXT_FMT[fmt]
        jt = result["text"].get(target_arm, {}).get(fmt)
        if not jt or jt.get("subset_only"):
            result["match"][a["name"]] = {key: int(a[key]), "note": f"{target_arm} has no {fmt} text flip in this run; start value kept"}
            return {}
        target, target_sub = jt["flip"], jt["sub_flip"]
        kmax = KD_MAX if key == "kd" else int(cfg.get("k_max", 200))
        Q = qrot(BANDS[a["band"]], a.get("seed", 0)) if a["mode"] == "dis" else None
        grid: dict = {}

        def fk(kk):
            kk = int(min(max(kk, 1), kmax))
            if kk not in grid:
                grid[kk] = text_eval(dict(a, **{key: kk}), ps, Q=Q)
                log(f"  {a['name']} {key} {kk}: {fmt} subset flip {grid[kk]['flip']:.4f} (target {target_arm} {target_sub:.4f})")
            return grid[kk]["flip"]

        k0 = int(a[key])
        f0 = fk(k0)
        best, pre, full0 = None, {}, None
        if abs(f0 - target_sub) <= LL_TOL:
            rr = text_eval(dict(a, **{key: k0}), pr, Q=Q)
            full0 = combine(grid[k0], rr)["flip"]
            if abs(full0 - target) <= LL_TOL:
                best, pre = k0, {ps: grid[k0], pr: rr}
        if best is None:
            kk, lo, hi = k0, None, None
            for _ in range(int(cfg.get("ll_evals", 8))):
                f = fk(kk)
                if abs(f - target_sub) <= LL_TOL:
                    break
                if f < target_sub:
                    lo = kk if lo is None or kk > lo else lo
                else:
                    hi = kk if hi is None or kk < hi else hi
                if lo is not None and hi is not None:
                    if hi - lo <= 1:
                        break
                    flo, fhi = grid[lo]["flip"], grid[hi]["flip"]
                    kk = int(min(max(round(lo + (target_sub - flo) / max(fhi - flo, 1e-6) * (hi - lo)), lo + 1), hi - 1))
                elif lo is not None:
                    kk = int(min(kmax, max(lo + 1, round(lo * 1.5))))
                    if kk == lo:
                        break
                else:
                    kk = int(max(1, min(hi - 1, round(hi * 0.66))))
                    if kk >= hi:
                        break
            best = min(grid, key=lambda x: abs(grid[x]["flip"] - target_sub))
            pre = {ps: grid[best]}
        a[key] = int(best)
        result["arm_specs"][a["name"]][key] = int(best)
        rec = {key: int(best), "start": k0, "target_arm": target_arm, "match_on": fmt, "target_flip": target, "target_sub_flip": target_sub,
               "start_full_flip": full0, "grid": {str(x): {"flip": r["flip"], "kl": r["kl"], "removed": r["removed"]} for x, r in sorted(grid.items())},
               "seconds": time.time() - t0}
        result["match"][a["name"]] = rec
        if a["name"] == LL_ARM:
            result["ll"] = dict(rec, k=int(best), k0=k0)
        log(f"{a['name']} {key} {best} (start {k0}: {fmt} subset flip {f0:.4f}" + (f", full {full0:.4f}" if full0 is not None else "")
            + f"; target {target_arm} {target_sub:.4f} / {target:.4f}; {len(grid)} subset evals, {time.time()-t0:.0f}s)")
        save()
        return pre

    def kl_search(a):
        """Run 25: the integer parameter of arm a (a["search"]: key n for rsrand, k for ll) whose chat KL on the 300 chat-wrapped texts
        (csub + crest, no generation) is within KL_TOL of the target (cfg rs_kl or j_kl, Run 20 B's values): the start value, secant steps
        toward the target (at most x1.6 + 2 and +12 per step) until it is bracketed, interpolation inside the bracket; at most cfg kl_evals
        evaluations; anchors (rsrand n 0 = plain J, this container's jcheck KL; ll k 18, Run 20 B's 0.5790) only steer the steps. The
        closest evaluated value is kept; its 300-text result is the arm's text damage"""
        t0 = time.time()
        sp = a["search"]
        key, sign = sp["key"], int(sp["sign"])
        tgt = float(cfg.get(sp["target"], RS_KL if sp["target"] == "rs_kl" else J_KL))
        xmin, xmax = int(sp["lo"]), int(sp["hi"])
        x = int(min(max(int(cfg.get(sp["x0_cfg"], a[key])), xmin), xmax))
        grid: dict = {}
        anchors: dict = {}
        if a["mode"] == "rsrand":
            jt = (result["text"].get(JCHECK) or {}).get("chat") or {}
            anchors[0] = float(jt.get("kl", cfg.get("j_kl", J_KL)))
        elif a["mode"] == "ll":
            anchors[18] = float(cfg.get("ll18_kl", LL18_KL))

        why = "max_evals"
        for _ in range(int(cfg.get("kl_evals", 6))):
            if x not in grid:
                a2 = dict(a, **{key: int(x)})
                grid[x] = combine(text_eval(a2, "csub"), text_eval(a2, "crest"))
                log(f"  {a['name']} {key} {x}: chat KL {grid[x]['kl']:.4f}, flip {grid[x]['flip']:.4f} (target KL {tgt:.4f}, {time.time() - t0:.0f}s)")
                save()
            if abs(grid[x]["kl"] - tgt) <= KL_TOL:
                why = "matched"
                break
            nx, stop = search_step({**anchors, **{p: v["kl"] for p, v in grid.items()}}, tgt, sign, xmin, xmax, set(grid))
            if nx is None:
                why = stop
                break
            x = nx
        best = min(grid, key=lambda p: (abs(grid[p]["kl"] - tgt), p))
        a[key] = int(best)
        result["arm_specs"][a["name"]][key] = int(best)
        rec = {key: int(best), "target_kl": tgt, "kl": grid[best]["kl"], "flip": grid[best]["flip"], "matched": bool(abs(grid[best]["kl"] - tgt) <= KL_TOL),
               "stop": why, "tol": KL_TOL, "anchors": {str(p): v for p, v in anchors.items()}, "start": int(cfg.get(sp["x0_cfg"], SPEC[a["name"]].get(key) or 0)),
               "grid": {str(p): {"kl": r["kl"], "flip": r["flip"], "sub_kl": r["sub_kl"], "sub_flip": r["sub_flip"], "removed": r["removed"]}
                        for p, r in sorted(grid.items())}, "n_evals": len(grid), "seconds": time.time() - t0}
        if a["mode"] == "rsrand":
            rec["target_flip"] = float(cfg.get("rs_flip", RS_FLIP))
        result["kl_search"][a["name"]] = rec
        result["text"][a["name"]] = {"own": "chat", "chat": grid[best], "seconds": time.time() - t0, "from_search": True}
        log(f"{a['name']} {key} {best}: chat KL {grid[best]['kl']:.4f} (target {tgt:.4f}, matched {rec['matched']}, {why}), flip "
            f"{grid[best]['flip']:.4f}; {len(grid)} evaluations ({time.time() - t0:.0f}s)")
        save()
        return rec

    def stated(a_):
        o = result["th"].get("th_state", {}).get("conds", {}).get(a_)
        if not o:
            return None
        return float(np.mean([score_state(r["text_raw"], th[int(i)]["answer"], th[int(i)]["accept"])["lenient"] for i, r in o.items()]))

    # ---------------------------------------------------------------- restore test (Run 23)
    def restore_run(a):
        from jsp import interv

        t0 = time.time()
        S = tset["th_state"]
        aj = dict(SPEC["jin|24-49|k10|chat"])
        layers = BANDS[aj["band"]]
        kind = a["kind"]
        out = {}
        meta = {"kind": kind, "m_mean": [], "n_desc_mean": []}
        plist = list(range(len(S["prompts"])))
        bl = [[plist[j] for j in bidx] for bidx in token_batches(lm, [S["prompts"][i] for i in plist], max_tokens=8000, max_rows=64)]
        for ci, ch in enumerate(bl):
            b0 = lm.encode([S["prompts"][i] for i in ch], offsets=True)
            desc = {}
            for r_i, i in enumerate(ch):
                it = th[S["rows"][i]["item"]]
                txt = b0.texts[r_i]
                s0 = txt.lower().find(it["bridge_desc"].lower())
                desc[i] = [t for t, (cs, ce) in enumerate(b0.offsets[r_i]) if s0 >= 0 and ce > cs and ce > s0 and cs < s0 + len(it["bridge_desc"])]
            cap = lm.run(b0, capture=layers).acts
            HC = {l: {i: cap[l][r_i, desc[i]].float() for r_i, i in enumerate(ch) if desc[i]} for l in layers}
            del cap, b0
            surf = {i: info[S["rows"][i]["item"]].get("br_gold_ids", []) for i in ch}
            allS = sorted({t for v in surf.values() for t in v})
            col = {t: j for j, t in enumerate(allS)}
            RID: dict = {l: {} for l in layers}
            RC: dict = {l: {} for l in layers}
            for l in layers:
                if not allS:
                    break
                Jm = ops.J(l).float()
                JJl = Jm @ Jm.T
                nrm = ops.atom_norms(l)
                St = torch.tensor(allS, device=dev)
                Ys = ((ops.W[St].float() * ops.g) @ JJl) / nrm[St][:, None]
                cosM = torch.empty(ops.V, len(allS), device=dev)
                for s_ in range(0, ops.V, 16384):
                    cosM[s_ : s_ + 16384] = ((ops.W[s_ : s_ + 16384].float() * ops.g) @ Ys.T) / nrm[s_ : s_ + 16384, None]
                cosM[~ops.valid] = -1.0
                for i in ch:
                    if not desc[i] or not surf[i]:
                        continue
                    cmax = cosM[:, [col[t] for t in surf[i]]].max(1).values
                    cmax[torch.tensor(surf[i], device=dev)] = 2.0
                    top = cmax.topk(RB_CAP)
                    ids = top.indices[top.values >= TAU9A]
                    RID[l][i] = ids
                    if kind == "rc":
                        Hc = HC[l][i]
                        c = ops.proj(Hc, l)
                        avail = ops.valid[None, :].expand(Hc.shape[0], -1).clone()
                        avail[:, ids] = False
                        tgt = c[:, ids]
                        pick = torch.empty(Hc.shape[0], ids.numel(), dtype=torch.long, device=dev)
                        ar = torch.arange(Hc.shape[0], device=dev)
                        for j in range(ids.numel()):
                            dd = (c - tgt[:, j : j + 1]).abs()
                            dd[~avail] = float("inf")
                            pj = dd.argmin(-1)
                            pick[:, j] = pj
                            avail[ar, pj] = False
                        RC[l][i] = pick
                        del c, avail, dd
                del JJl, Ys, cosM, Jm
            meta["m_mean"].append(float(np.mean([v.numel() for l in layers for v in RID[l].values()])) if any(RID[l] for l in layers) else 0.0)
            meta["n_desc_mean"].append(float(np.mean([len(v) for v in desc.values()])))
            seqs = {i: lm.encode([S["prompts"][i]]).ids[0].tolist() for i in ch}
            start = {i: len(seqs[i]) for i in ch}
            why = {i: "max" for i in ch}
            live = list(ch)
            for step in range(int(S["max_new"])):
                if not live:
                    break
                b = batch_of(live, seqs)
                ex = C.clean_top_tokens(lm, b, R2.EK)
                eds = make_edits(aj, S, b, live, STREAMS["th_state"], ci * 1000 + step, None, ex)

                def wrap(l, fn, live=tuple(live), T=b.attn.shape[1]):
                    def w(resid):
                        resid = fn(resid)
                        if resid.shape[1] != T:
                            return resid
                        rr, pp, H, A = [], [], [], []
                        for j, i in enumerate(live):
                            if i not in RID[l]:
                                continue
                            P = desc[i]
                            rr += [j] * len(P)
                            pp += P
                            H.append(HC[l][i])
                            A.append(RID[l][i][None, :].expand(len(P), -1) if kind == "rb" else RC[l][i])
                        if not rr:
                            return resid
                        mm = max(max(x.shape[1] for x in A), 1)
                        idm = torch.full((len(rr), mm), -1, dtype=torch.long, device=dev)
                        o_ = 0
                        for x in A:
                            idm[o_ : o_ + x.shape[0], : x.shape[1]] = x
                            o_ += x.shape[0]
                        ok_ = idm >= 0
                        At = ops.atoms(l, idm.clamp_min(0).reshape(-1)).reshape(len(rr), mm, -1) * ok_[..., None].float()
                        X = resid[rr, pp].float()
                        d_ = interv._remove_span(torch.cat(H) - X, At)
                        resid = resid.clone()
                        resid[rr, pp] = (X + d_).to(resid.dtype)
                        return resid

                    return w

                lg, _ = lm.next_logits(b, edits=[(l, wrap(l, fn)) for l, fn in eds])
                lg = lg.float()
                if step == 0:
                    for j, i in enumerate(live):
                        out[i] = read0(S, i, lg[j])
                nxt = lg.argmax(-1).tolist()
                still = []
                for j, i in enumerate(live):
                    if int(nxt[j]) in eos:
                        why[i] = "eos"
                        continue
                    seqs[i].append(int(nxt[j]))
                    if state_done(tok.decode(seqs[i][start[i]:], skip_special_tokens=True), S["nw"][i]):
                        why[i] = "done"
                        continue
                    still.append(i)
                live = still
                del b, lg
            for i in ch:
                txt = tok.decode(seqs[i][start[i]:], skip_special_tokens=True)
                out[i].update({"text_raw": txt, "n_new": len(seqs[i]) - start[i], "stop": why[i], "zipf": zipf(parse_answer(txt)["first"]),
                               "text": txt.strip(), "n_desc": len(desc[i]), "m": int(np.mean([RID[l][i].numel() for l in layers if i in RID[l]])) if any(i in RID[l] for l in layers) else 0})
            del HC, RID, RC
            torch.cuda.empty_cache()
        meta["seconds"] = time.time() - t0
        return out, meta

    # ---------------------------------------------------------------- atom log of plain J 24-49 (step 0 of th_state, bridge items)
    def atom_log(a):
        t0 = time.time()
        S = tset["th_state"]
        rows = [j for j, r in enumerate(S["rows"]) if th[r["item"]]["task"] in BRIDGE_TASKS and th[r["item"]].get("bridge")]
        layers = BANDS[a["band"]]
        rec_items, seen = {}, set()

        def first_ids(phrases):
            ws_ = [str(x).split()[0] for x in phrases if x and str(x).split()]
            return [t for t in R2._first_ids(lm, ws_) if tok.decode([t]).strip()]

        for bidx in token_batches(lm, [S["prompts"][j] for j in rows], max_tokens=8000, max_rows=64):
            rb = [rows[i] for i in bidx]
            b = lm.encode([S["prompts"][j] for j in rb], offsets=True)
            ex = C.clean_top_tokens(lm, b, R2.EK)
            pos = []
            for r_i, j in enumerate(rb):
                it = th[S["rows"][j]["item"]]
                txt = b.texts[r_i]
                s0 = txt.lower().find(it["bridge_desc"].lower())
                offs = b.offsets[r_i]
                desc = [t for t, (cs, ce) in enumerate(offs) if s0 >= 0 and ce > cs and ce > s0 and cs < s0 + len(it["bridge_desc"])]
                pos.append((desc, int(b.lengths[r_i]) - 1))
            pr = torch.tensor([r_i for r_i, (dsc, fin) in enumerate(pos) for _ in dsc + [fin]], device=dev)
            pp = torch.tensor([q_ for dsc, fin in pos for q_ in dsc + [fin]], device=dev)
            got: dict = {}
            eds = make_edits(a, S, b, rb, STREAMS["th_state"], 0, None, ex.to(dev))

            def wrap(l, fn):
                def w(resid):
                    if resid.shape[1] == b.attn.shape[1] and pr.numel():
                        z = ops.readout(resid[pr, pp].float(), l)
                        z[:, ~ops.valid] = float("-inf")
                        z.scatter_(1, ex.to(dev)[pr, pp], float("-inf"))
                        got[l] = z.topk(int(a["k"]), dim=-1).indices.cpu().tolist()
                        del z
                    return fn(resid)
                return w

            lm.next_logits(b, edits=[(l, wrap(l, fn)) for l, fn in eds])
            k_ = 0
            for r_i, j in enumerate(rb):
                it = th[S["rows"][j]["item"]]
                dsc, fin = pos[r_i]
                n_ = len(dsc) + 1
                per = {str(l): got[l][k_ : k_ + n_] for l in layers if l in got}
                k_ += n_
                desc_l = it["bridge_desc"].lower()
                qq = it["q"]
                i0 = qq.lower().find(desc_l)
                outside = (qq[:i0] + " " + qq[i0 + len(desc_l):]) if i0 >= 0 else qq
                rel = [w for w in words(outside) if w not in STOP and w not in NEGATORS and len(w) > 2]
                ent = {"item": S["rows"][j]["item"], "task": it["task"], "desc_tokens": [tok.decode([int(b.ids[r_i, t_])]) for t_ in dsc],
                       "n_desc": len(dsc), "removed": per,
                       "bridge_ids": first_ids([it["bridge"], it.get("bridge_disp", it["bridge"])] + list(it.get("bridge_accept", []) or [])),
                       "answer_ids": first_ids([it["answer"], it.get("answer_disp", it["answer"])] + list(it["accept"])),
                       "relation_words": rel, "relation_ids": first_ids(rel)}
                rec_items[it["id"]] = ent
                for v in per.values():
                    for row in v:
                        seen.update(row)
            del b, ex
            torch.cuda.empty_cache()
        result["atoms"] = {"arm": a["name"], "layers": layers, "k": int(a["k"]), "items": rec_items,
                           "strings": {str(i): tok.decode([i]) for i in sorted(seen)}, "seconds": time.time() - t0,
                           "note": "removed[layer] = one list of k ids per logged position: the bridge-description tokens in order, then the final position"}
        log(f"atom log {a['name']}: {len(rec_items)} bridge items, layers {layers[0]}-{layers[-1]}, {len(seen)} distinct ids ({time.time()-t0:.0f}s)")
        save()

    # ---------------------------------------------------------------- Part M (Run 24): what the operator resets, logged inside its own pass
    ANS1: dict = {}
    STR_IDS: set = set()

    def clean_answer_ids():
        """per th_state prompt: the gold first token with the highest clean step-0 logit (run_set's batches; computed once)"""
        if not ANS1:
            S = tset["th_state"]
            plist = list(range(len(S["prompts"])))
            for bidx in token_batches(lm, [S["prompts"][i] for i in plist], max_tokens=8000, max_rows=64):
                ch = [plist[j] for j in bidx]
                b = batch_of(ch, {i: lm.encode([S["prompts"][i]]).ids[0].tolist() for i in ch})
                lg, _ = lm.next_logits(b, edits=[])
                lg = lg.float()
                for j, i in enumerate(ch):
                    g = S["gold"][i]
                    ANS1[i] = int(g[int(lg[j, torch.as_tensor(g, device=lg.device)].argmax())]) if g else -1
                del b, lg
        return ANS1

    def lead_id(word):
        """first token of the word with a leading space"""
        ids_ = tok.encode(" " + str(word).strip(), add_special_tokens=False)
        return int(ids_[0]) if ids_ else -1

    def op_select(h, exa, l, k, rs):
        """the operator's choice at positions h [n, D], as R9C._jin_edit_u / R9C._rs_edit_u make it: readout z over the valid vocabulary,
        zx = z with the skip set exa (the intact top-10 next tokens) at -inf; ids [n, k] and ok [n, k] (the reset atoms are ids[ok]); for
        readout-safe the spared candidates per position (ranked above the last reset atom, atom cosine >= tau with a skip-set token's atom)"""
        z = ops.readout(h, l)
        z[:, ~ops.valid] = float("-inf")
        zx = z.clone()
        zx.scatter_(1, exa, float("-inf"))
        if not rs:
            ids = zx.topk(k, dim=-1).indices
            return z, zx, ids, torch.ones_like(ids, dtype=torch.bool), None
        cand = zx.topk(M_RS, dim=-1).indices
        bad = R9C._bad_u(ops, cand, exa, TAU9A, jj(l), ops.atom_norms(l))
        rank = torch.arange(M_RS, device=h.device).expand(cand.shape[0], M_RS)
        pick = torch.where(bad, rank + M_RS, rank).topk(k, dim=-1, largest=False).indices
        ok = ~bad.gather(1, pick)
        ids = cand.gather(1, pick)
        depth = ((pick + 1) * ok).max(-1).values.tolist()
        cl, bl = cand.tolist(), bad.tolist()
        spared = [[c_ for c_, b_ in zip(cl[p][: depth[p]], bl[p][: depth[p]]) if b_] for p in range(len(cl))]
        return z, zx, ids, ok, spared

    def tgt_stats(z, zx, ids, ok, exa, A, t, l):
        """per position for the token t [n] (-1 none): readout rank over the valid vocabulary, rank once the skip set is set aside (0 when t
        is in it), in the skip set, reset, and the squared share ||P_S u_t||^2 of t's unit atom in the span S of the reset atoms"""
        from jsp import interv

        tt = t.clamp_min(0)
        rank = (z > z.gather(1, tt[:, None])).sum(-1) + 1
        skip = (exa == tt[:, None]).any(-1)
        rank_x = torch.where(skip, torch.zeros_like(rank), (zx > zx.gather(1, tt[:, None])).sum(-1) + 1)
        rem = ((ids == tt[:, None]) & ok).any(-1)
        P = interv._remove_span(ops.atoms(l, tt), A)
        share = (P * P).sum(-1)
        return torch.stack([rank.float(), rank_x.float(), skip.float(), rem.float(), share.float()], -1)

    def mlog_run(a):
        """Part M on the two-step stated prompt (th_state), step 0, run_set's batches: the arm's own forward pass (J or readout-safe at
        every real position of every band layer) with, at every band layer, the operator's choice recomputed from the residual entering
        the edit at the bridge-description tokens and the final position (MLOG_FIELDS per position: bridge leading-space token b_*,
        answer token a_* (gold first token with the highest clean step-0 logit), any bridge surface form reset / in the skip set bs_*);
        at the final position the reset ids, the skip set and (readout-safe) the spared ids; step-0 readouts (bit-identity check against
        the Part R arm of the same operator)"""
        t0 = time.time()
        S = tset["th_state"]
        rs = a["lesion"] == "rs"
        layers = BANDS[a["band"]]
        k = int(a["k"])
        ans = clean_answer_ids()
        al = {"mode": a["lesion"], "band": a["band"], "k": k, "mu": a["mu"], "name": a["name"], "kd": None, "seed": 0, "parts": "C"}
        plist = [i for i in range(len(S["prompts"])) if th[S["rows"][i]["item"]]["task"] in BRIDGE_TASKS and th[S["rows"][i]["item"]].get("bridge")
                 and hop2_q(th[S["rows"][i]["item"]]["q"], th[S["rows"][i]["item"]]["bridge_desc"],
                            th[S["rows"][i]["item"]].get("bridge_disp", th[S["rows"][i]["item"]]["bridge"]))[0]]
        recs = {}
        for ci, bidx in enumerate(token_batches(lm, [S["prompts"][i] for i in plist], max_tokens=8000, max_rows=64)):
            ch = [plist[j] for j in bidx]
            seqs = {i: lm.encode([S["prompts"][i]]).ids[0].tolist() for i in ch}
            b = batch_of(ch, seqs)
            ex = C.clean_top_tokens(lm, b, R2.EK)
            pos = [[int(x) for x in (S.get("desc_pos") or [[]] * len(S["prompts"]))[i]] + [len(seqs[i]) - 1] for i in ch]
            its = [th[S["rows"][i]["item"]] for i in ch]
            bid = [lead_id(it.get("bridge_disp", it["bridge"])) for it in its]
            surf = [list(info[S["rows"][i]["item"]].get("br_gold_ids", [])) for i in ch]
            pr = torch.tensor([j for j, P_ in enumerate(pos) for _ in P_], device=dev)
            pp = torch.tensor([q_ for P_ in pos for q_ in P_], device=dev)
            tb = torch.tensor([bid[j] for j, P_ in enumerate(pos) for _ in P_], device=dev)
            ta = torch.tensor([ans[i] for j, i in enumerate(ch) for _ in pos[j]], device=dev)
            gsurf = [list(S["gold"][i]) for i in ch]

            def padded(lists):
                t_ = torch.full((pp.numel(), max(1, max(len(x) for x in lists))), -1, dtype=torch.long, device=dev)
                o_ = 0
                for j, P_ in enumerate(pos):
                    if lists[j]:
                        t_[o_ : o_ + len(P_), : len(lists[j])] = torch.tensor(lists[j], device=dev)
                    o_ += len(P_)
                return t_

            sf, af = padded(surf), padded(gsurf)
            exa_all = ex.to(dev)[pr, pp]
            got: dict = {}

            def wrap(l, fn):
                def w(resid):
                    if resid.shape[1] == b.attn.shape[1]:
                        vals, fids, fsp = [], [], []
                        for s_ in range(0, pp.numel(), 256):
                            e_ = min(pp.numel(), s_ + 256)
                            exa = exa_all[s_:e_]
                            z, zx, ids, ok, spared = op_select(resid[pr[s_:e_], pp[s_:e_]].float(), exa, l, k, rs)
                            A = ops.atoms(l, ids.reshape(-1)).reshape(ids.shape[0], k, -1) * ok[..., None].float()
                            anyf = []
                            for T_ in (sf[s_:e_], af[s_:e_]):
                                m_ = T_[:, None, :] >= 0
                                anyf.append(((ids[:, :, None] == T_[:, None, :]) & ok[:, :, None] & m_).flatten(1).any(-1)[:, None].float())
                                anyf.append(((exa[:, :, None] == T_[:, None, :]) & m_).flatten(1).any(-1)[:, None].float())
                            vals.append(torch.cat([tgt_stats(z, zx, ids, ok, exa, A, tb[s_:e_], l), tgt_stats(z, zx, ids, ok, exa, A, ta[s_:e_], l)]
                                                  + anyf, -1).cpu())
                            fids += torch.where(ok, ids, torch.full_like(ids, -1)).tolist()
                            fsp += spared if spared is not None else [[] for _ in range(ids.shape[0])]
                            del z, zx, A
                        got[l] = (torch.cat(vals).tolist(), fids, fsp)
                    return fn(resid)

                return w

            eds = make_edits(al, S, b, ch, STREAMS["th_state"], ci * 1000, None, ex)
            lg, _ = lm.next_logits(b, edits=[(l, wrap(l, fn)) for l, fn in eds])
            lg = lg.float()
            o_ = 0
            for j, i in enumerate(ch):
                it = its[j]
                n_ = len(pos[j])
                rows, fin_ids, fin_sp = {}, {}, {}
                for l in layers:
                    if l not in got:
                        continue
                    V_, I_, SP_ = got[l]
                    rows[str(l)] = [[round(x, 4) if c_ in (4, 9) else int(x) for c_, x in enumerate(r_)] for r_ in V_[o_ : o_ + n_]]
                    fin_ids[str(l)] = [x for x in I_[o_ + n_ - 1] if x >= 0]
                    STR_IDS.update(fin_ids[str(l)])
                    if rs:
                        fin_sp[str(l)] = SP_[o_ + n_ - 1]
                        STR_IDS.update(fin_sp[str(l)])
                o_ += n_
                skip_f = [int(x) for x in ex[j, pos[j][-1]].tolist()]
                STR_IDS.update(skip_f + surf[j] + gsurf[j] + [x for x in (bid[j], ans[i]) if x >= 0])
                recs[it["id"]] = {"item": S["rows"][i]["item"], "prompt": i, "task": it["task"], "n_desc": n_ - 1, "bridge_id": bid[j], "answer_id": ans[i],
                                  "surface_ids": surf[j], "answer_surface_ids": gsurf[j], "skip_final": skip_f, "rows": rows, "removed_final": fin_ids,
                                  "spared_final": fin_sp if rs else None, "step0": read0(S, i, lg[j])}
            del b, ex, lg, got
            torch.cuda.empty_cache()
        result.setdefault("mlog", {})[a["name"]] = {"lesion": a["lesion"], "band": a["band"], "layers": layers, "k": k, "fields": MLOG_FIELDS, "items": recs,
                                                    "seconds": time.time() - t0,
                                                    "note": "rows[layer] = one MLOG_FIELDS row per logged position: the bridge-description tokens in order, "
                                                            "then the final position; ranks over the valid vocabulary (rank_x 0 = in the skip set)"}
        result["mlog_strings"] = {str(i): tok.decode([int(i)]) for i in sorted(STR_IDS)}
        fin = [v["rows"][str(l)][-1] for v in recs.values() for l in layers if str(l) in v["rows"]]
        log(f"{a['name']}: {len(recs)} items, final position over layers {layers[0]}-{layers[-1]}: bridge reset {np.mean([r_[3] for r_ in fin]):.3f}, "
            f"in skip {np.mean([r_[2] for r_ in fin]):.3f}, share {np.mean([r_[4] for r_ in fin]):.3f}; answer reset {np.mean([r_[8] for r_ in fin]):.3f}, "
            f"in skip {np.mean([r_[7] for r_ in fin]):.3f} ({time.time() - t0:.0f}s)")
        save()

    def nlog_run(a):
        """Part M on the naming battery (a_name, the kept items), step 0, run_set's batches, readout-safe 29-59: at the answer position (the
        final prompt position) at every band layer the reset, spared and skip-set ids and whether a gold first token (S["gold"]) is reset,
        spared or in the skip set, with the best gold readout rank; step-0 readouts (bit-identity check against Run 20 B's arm)"""
        t0 = time.time()
        S = aset["a_name"]
        layers = BANDS[a["band"]]
        k = int(a["k"])
        al = {"mode": a["lesion"], "band": a["band"], "k": k, "mu": a["mu"], "name": a["name"], "kd": None, "seed": 0, "parts": "B"}
        rs = a["lesion"] == "rs"
        plist = list(S["les_idx"])
        recs = {}
        for ci, bidx in enumerate(token_batches(lm, [S["prompts"][i] for i in plist], max_tokens=8000, max_rows=64)):
            ch = [plist[j] for j in bidx]
            seqs = {i: lm.encode([S["prompts"][i]]).ids[0].tolist() for i in ch}
            b = batch_of(ch, seqs)
            ex = C.clean_top_tokens(lm, b, R2.EK)
            pr = torch.arange(len(ch), device=dev)
            pp = torch.tensor([len(seqs[i]) - 1 for i in ch], device=dev)
            gold = [list(S["gold"][i]) for i in ch]
            gf = torch.full((len(ch), max(1, max(len(g) for g in gold))), -1, dtype=torch.long, device=dev)
            for j, g in enumerate(gold):
                if g:
                    gf[j, : len(g)] = torch.tensor(g, device=dev)
            gm = gf >= 0
            exa = ex.to(dev)[pr, pp]
            got: dict = {}

            def wrap(l, fn):
                def w(resid):
                    if resid.shape[1] == b.attn.shape[1]:
                        z, zx, ids, ok, spared = op_select(resid[pr, pp].float(), exa, l, k, rs)
                        g_rem = ((ids[:, :, None] == gf[:, None, :]) & ok[:, :, None] & gm[:, None, :]).flatten(1).any(-1)
                        zg = torch.where(gm, z.gather(1, gf.clamp_min(0)), torch.full_like(gf, float("-inf"), dtype=z.dtype)).max(-1).values
                        g_rank = (z > zg[:, None]).sum(-1) + 1
                        got[l] = (torch.where(ok, ids, torch.full_like(ids, -1)).tolist(), spared or [[] for _ in range(ids.shape[0])], g_rem.tolist(),
                                  g_rank.tolist())
                        del z, zx
                    return fn(resid)

                return w

            eds = make_edits(al, S, b, ch, STREAMS["a_name"], ci * 1000, None, ex)
            lg, _ = lm.next_logits(b, edits=[(l, wrap(l, fn)) for l, fn in eds])
            lg = lg.float()
            g_skip = ((exa[:, :, None] == gf[:, None, :]) & gm[:, None, :]).flatten(1).any(-1).tolist()
            for j, i in enumerate(ch):
                gs = set(gold[j])
                rec = {"item": S["rows"][i]["item"], "gold_ids": gold[j], "skip": [int(x) for x in exa[j].tolist()], "gold_skip": int(g_skip[j]),
                       "removed": {}, "spared": {}, "gold_removed": {}, "gold_spared": {}, "gold_rank": {}, "step0": read0(S, i, lg[j])}
                for l in layers:
                    if l not in got:
                        continue
                    I_, SP_, GR_, RK_ = got[l]
                    rec["removed"][str(l)] = [x for x in I_[j] if x >= 0]
                    rec["spared"][str(l)] = SP_[j]
                    rec["gold_removed"][str(l)] = int(GR_[j])
                    rec["gold_spared"][str(l)] = int(any(x in gs for x in SP_[j]))
                    rec["gold_rank"][str(l)] = int(RK_[j])
                    STR_IDS.update(rec["removed"][str(l)] + SP_[j])
                STR_IDS.update(rec["skip"] + gold[j])
                recs[str(i)] = rec
            del b, ex, lg, got
            torch.cuda.empty_cache()
        result.setdefault("nlog", {})[a["name"]] = {"lesion": a["lesion"], "band": a["band"], "layers": layers, "k": k, "items": recs, "seconds": time.time() - t0,
                                                    "note": "keys are a_name prompt indices; ids at the answer position (the final prompt position) at step 0"}
        result["mlog_strings"] = {str(i): tok.decode([int(i)]) for i in sorted(STR_IDS)}
        nsp = [len(v["spared"][str(l)]) for v in recs.values() for l in layers if str(l) in v["spared"]]
        log(f"{a['name']}: {len(recs)} naming items, spared per position {np.mean(nsp) if nsp else float('nan'):.2f}, gold reset "
            f"{np.mean([x for v in recs.values() for x in v['gold_removed'].values()]):.3f}, gold spared "
            f"{np.mean([x for v in recs.values() for x in v['gold_spared'].values()]):.3f}, gold in skip {np.mean([v['gold_skip'] for v in recs.values()]):.3f} "
            f"({time.time() - t0:.0f}s)")
        save()

    if "C" in parts and cfg.get("atom_log", False):
        try:
            atom_log(dict(SPEC[J2449]))
        except Exception as e:  # noqa: BLE001
            import traceback

            result["atoms"] = {"error": repr(e), "trace": traceback.format_exc()[-2000:]}
            log(f"atom log failed: {e!r}")
            save()

    # ---------------------------------------------------------------- arms outer, readouts inner
    for a in arms:
        try:
            a_ = a["name"]
            t_c = time.time()
            if time.time() - t_start > t_max:
                result["skipped"].append([a_, "all"])
                log(f"{a_} skipped (t_max {t_max:.0f}s)")
                save()
                continue
            Q = None
            if a["mode"] == "dis":
                Q = qrot(BANDS[a["band"]], a.get("seed", 0))
            pre = None
            if a_ == LL_ARM:
                if cfg.get("ll_k"):  # k fixed by the launch (the naming container's match), no search here
                    a["k"] = int(cfg["ll_k"])
                    result["arm_specs"][a_]["k"] = a["k"]
                    result["ll"] = {"k": a["k"], "fixed_from_cfg": True, "note": "k from cfg ll_k (the other container's match); no search"}
                    log(f"LL k {a['k']} from cfg (no search)")
                else:
                    pre = match_param(a, J_CHAT, str(cfg.get("ll_match", "chat")))
            elif a.get("match"):
                pre = match_param(a, a["match"], "chat")
            text_skip = cfg["text_skip"] if cfg.get("text_skip") is not None else TEXT_SKIP_C
            if a["mode"] == "restore":
                if "C" in parts:
                    out_r, meta_r = restore_run(a)
                    result["th"]["th_state"]["conds"][a_] = {str(i): o for i, o in sorted(out_r.items())}
                    result.setdefault("restore", {})[a_] = meta_r
                    result["seconds"].setdefault(a_, {})["th_state"] = meta_r["seconds"]
                    st_ = stated(a_)
                    log(f"{a_}: {meta_r['seconds']:.0f}s, stated lenient {st_:.3f}, atoms restored per position {np.mean(meta_r['m_mean']):.1f}, "
                        f"description tokens {np.mean(meta_r['n_desc_mean']):.1f}")
                    save()
                continue
            if a["mode"] in ("mlog", "nlog"):
                if ("C" if a["mode"] == "mlog" else "B") in parts:
                    try:
                        (mlog_run if a["mode"] == "mlog" else nlog_run)(a)
                    except Exception as e:  # noqa: BLE001
                        import traceback

                        result.setdefault(a["mode"], {})[a_] = {"error": repr(e), "trace": traceback.format_exc()[-3000:]}
                        log(f"{a_} failed: {e!r}")
                        save()
                    torch.cuda.empty_cache()
                result["seconds"].setdefault(a_, {})["arm"] = time.time() - t_c
                continue
            if a["mode"] == "clean" or a.get("text") == "none":
                pass
            elif a.get("text") == "kl_search":
                kl_search(a)
            elif a.get("text") == "chat":
                t0_ = time.time()
                o_ = combine(text_eval(a, "csub", Q=Q), text_eval(a, "crest", Q=Q))
                result["text"][a_] = {"own": "chat", "chat": o_, "seconds": time.time() - t0_}
                log(f"text {a_}: chat flip {o_['flip']:.4f} (sub {o_['sub_flip']:.4f}), kl {o_['kl']:.4f} ({time.time() - t0_:.0f}s)")
            elif a.get("text") == "sub":
                t0_ = time.time()
                r_ = text_eval(a, "csub", Q=Q)
                result["text"][a_] = {"own": "chat_sub", "chat_sub": {"flip": r_["flip"], "kl": r_["kl"], "removed": r_["removed"], "n": len(r_["agree"])},
                                      "seconds": time.time() - t0_}
                log(f"text {a_}: chat subset flip {r_['flip']:.4f}, kl {r_['kl']:.4f} ({time.time() - t0_:.0f}s)")
            elif a_ in text_skip and not pre:
                log(f"text {a_} skipped (cfg text_skip: the other container measures it)")
            else:
                text_arm(a, Q=Q, pre=pre)
            todo = []
            if a.get("text_only"):
                result["seconds"].setdefault(a_, {})["arm"] = time.time() - t_c
                save()
                continue
            if a.get("k_cfg") and cfg.get(a["k_cfg"]) is not None:
                a["k"] = int(cfg[a["k_cfg"]])
                result["arm_specs"][a_]["k"] = a["k"]
            if "B" in a["parts"] and "B" in parts:
                todo += [(sn, aset[sn], result["anomia"]) for sn in B_SETS if sn in aset and (not a.get("sets") or sn in a["sets"])]
            if "C" in a["parts"] and "C" in parts:
                todo += [(sn, tset[sn], result["th"]) for sn in C_SETS if sn in tset and (sn == "th_prod" or sn in READS.get(a_, C_SETS))]
            for sn, S, dst in todo:
                if time.time() - t_start > t_hard:
                    result["skipped"].append([a_, sn])
                    log(f"{a_} {sn} skipped (t_hard {t_hard:.0f}s)")
                    continue
                t_s = time.time()
                pst = {} if a["mode"] in ("rs", "rspare", "rslast", "rsrand", "rslastx", "rsnb") else None
                out, rm = run_set(a, sn, S, STREAMS[sn], Q=Q, pst=pst)
                if sn in GEN_SETS and int(a.get("max_new") or S["max_new"]) > 1:
                    for i, o in out.items():
                        it = items[S["rows"][i]["item"]]
                        o["first"] = R5.first_word(o["text"])
                        o["correct"] = int(R5.name_correct(o["text"], it["accept"]))
                dst[sn]["conds"][a_] = {str(i): o for i, o in sorted(out.items())}
                log(f"  {a_} {sn}: {len(out)} prompts, {time.time() - t_s:.0f}s" + (f", first-word right {np.mean([o['correct'] for o in out.values()]):.3f}"
                    if out and all("correct" in o for o in out.values()) else ""))
                result["removed"].setdefault(a_, {})[sn] = rm
                result["seconds"].setdefault(a_, {})[sn] = time.time() - t_s
                if pst:
                    result["exempt"].setdefault(a_, {})[sn] = R9C._pst9c(pst, int(a["k"]))
                save()
            del Q
            torch.cuda.empty_cache()
            result["seconds"].setdefault(a_, {})["arm"] = time.time() - t_c
            nm = result["anomia"].get("a_name", {}).get("conds", {}).get(a_)
            sa = stated(a_)
            tx = result["text"].get(a_)
            log(f"{a_}: {time.time() - t_c:.0f}s" + (f", NAME greedy {np.mean([o['correct'] for o in nm.values()]):.3f}" if nm and all("correct" in o for o in nm.values()) else "")
                + (f", stated lenient {sa:.3f}" if sa is not None else "")
                + (f", flip {tx['own']} {tx[tx['own']]['flip']:.4f}" if tx else ""))
            save()
        except Exception as e:  # noqa: BLE001  one arm's failure does not end the container
            import traceback

            result.setdefault("errors", {})[a["name"]] = traceback.format_exc()[-3000:]
            log(f"{a['name']}: ERROR {type(e).__name__}: {str(e)[:300]}")
            save()
    result["done"] = True
    save()
    log(f"saved {out_path}, wall {result['wall_s']/60:.1f} min, usd est {result['usd_est']:.2f}, skipped {len(result['skipped'])}")
    return json.loads(json.dumps(result, default=lambda o: o.item() if hasattr(o, "item") else (o.tolist() if hasattr(o, "tolist") else str(o))))


# ======================================================================================================= Modal app (Run 25's image, Run 44's function)
MODAL_TIMEOUT_S = int(os.environ.get("LW600_T44", "360"))
STARTUP_TIMEOUT_S = 90
if modal is not None:
    app = modal.App(os.environ.get("LW600_APP44", "lw600-r44"))
    hf_vol = modal.Volume.from_name("jspace-hf-cache", create_if_missing=True)
    res_vol = modal.Volume.from_name("paperA-results", create_if_missing=True)
    _img = (
        modal.Image.debian_slim(python_version="3.11")
        .apt_install("git")
        .pip_install(
            "torch==2.15.0",
            "transformers==5.23.0",
            "huggingface_hub",
            "accelerate",
            "safetensors",
            "numpy",
            "scipy",
            "scikit-learn",
            "pyyaml",
        )
        .pip_install("git+https://github.com/anthropics/jacobian-lens.git")
        .pip_install("wordfreq==3.1.1")
        .env({"HF_HOME": "/cache/hf", "TOKENIZERS_PARALLELISM": "false", "PYTHONPATH": "/root/src"})
        .add_local_dir(str(V1 / "src" / "jsp"), "/root/src/jsp")
        .add_local_file(str(WS / POOL_REL), PATHS["pool"])
        .add_local_file(str(_HERE.parent / "lesion_formats.py"), f"{CODE}/lesion_formats.py")
        .add_local_file(str(_HERE.parent / "lesion_answers.py"), f"{CODE}/lesion_answers.py")
        .add_local_file(str(_HERE.parent / "run16_mhanomia.py"), f"{CODE}/run16_mhanomia.py")
        .add_local_file(str(_HERE.parent / "run19_ll_operator.py"), f"{CODE}/run19_ll_operator.py")
        .add_local_file(str(_HERE.parent / "run20_chatmu.py"), f"{CODE}/run20_chatmu.py")
        .add_local_file(str(_HERE.parent / "lesion_anomia.py"), f"{CODE}/lesion_anomia.py")
        .add_local_file(str(_HERE.parent / "run9c_lesion.py"), f"{CODE}/run9c_lesion.py")
        .add_local_file(str(_HERE.parent / "run9d_lesion.py"), f"{CODE}/run9d_lesion.py")
        .add_local_file(str(WS / "experiments" / "lw600" / "data" / "anomia_items_v1.json"), "/root/lw600_items/anomia_items_v1.json")
        .add_local_file(str(WS / "experiments" / "lw600" / "data" / "run9a_fictional_v1.json"), "/root/lw600_items/run9a_fictional_v1.json")
        .add_local_file(str(WS / "experiments" / "lw600" / "data" / "run16_items_v1.json"), "/root/lw600_items/run16_items_v1.json")
        .add_local_file(str(WS / "experiments" / "lw600" / "data" / "run20c_th_keep.json"), "/root/lw600_items/run20c_th_keep.json")
    )
    SECRETS = [modal.Secret.from_name("huggingface-secret")]

    @app.function(image=_img, gpu="H100", volumes={"/cache": hf_vol, "/results": res_vol}, secrets=SECRETS,
                  timeout=MODAL_TIMEOUT_S, startup_timeout=STARTUP_TIMEOUT_S, memory=98304, cpu=8, scaledown_window=2)
    def run44(model_key: str, stage: str, cfg_json: str = "{}") -> dict:
        """Run 44 (run44_probe._run20 on the naming battery, part B)"""
        out = _run20(model_key, stage, json.loads(cfg_json or "{}"), hf_vol, res_vol)
        out["modal_timeout_s"] = MODAL_TIMEOUT_S
        return out
