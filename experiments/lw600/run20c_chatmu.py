"""lw600 Run 20, container C (extended two-step battery). Qwen3.6-27B. run20_chatmu.py (container B, the naming battery, ran from it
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
           "th_h2state": 117, "th_h2ab": 118, "th_h2foil": 119}
STATE_Q = "{q}\nFill in the blank. Reply with the missing word only."
CUE_Q = STATE_Q + ' (Hint: the answer begins with "{cue}")'
REC_Q = "{q} A) {x} B) {y}. Answer with A or B."  # Run 16's
BR_Q = "Which is {desc}? A) {x} B) {y}. Answer with A or B."  # Run 16's
BRN_Q = "Which is {desc}? Reply with the name only."
VER_Q = "{q}\nIs the answer {x}? Answer yes or no."  # Run 16's
EX_MODES = ("jin", "mms", "ll", "rs")  # choose atoms, need the intact top-10 exclusion
B_SETS = ["a_name", "a_recog", "a_prop", "hard", "fok"]
C_SETS = ["th_state", "th_ab", "th_h2state", "th_h2ab", "th_cue", "th_brab", "th_brname", "th_ver", "th_h2foil", "th_prod"]  # in this order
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
SPEC["dis|24-49|match|chat"] = dict(A20("dis", "24-49", None, "chat", "C", kd=10, seed=0), name="dis|24-49|match|chat", match=J2449)
SPEC["dis_s1|24-49|match|chat"] = dict(A20("dis", "24-49", None, "chat", "C", kd=10, seed=1), name="dis_s1|24-49|match|chat", match=J2449)
ORDER_B = ["clean", J_CHAT, J_RAW, LL_ARM, "rs|29-59|k10|chat", "jin|29-49|k10|chat", "jin|24-49|k10|chat", "jin|16-49|k10|chat", "jin|24-59|k10|chat",
           "jin|16-59|k10|chat", "jin|50-59|k10|chat", "jin|16-28|k10|chat", "rs|24-59|k10|chat"]
ORDER_C = ["clean", J_CHAT, J2449, "ll|24-49|chat", "dis|24-49|match|chat", "dis_s1|24-49|match|chat", "jin|29-49|k10|chat", "jin|16-49|k10|chat",
           LL_ARM, "dis|29-59|kd4|chat", "dis|29-59|kd8|chat", "jin|16-59|k10|chat", J_RAW, "jin|24-59|k10|chat", "mms|29-59|k10|raw", "dis|29-59|kd2|chat"]
ORDER_BC = ORDER_B + [n for n in ORDER_C if n not in ORDER_B]
ARMS = [SPEC[n] for n in ORDER_BC]
_H2 = ["th_h2state", "th_h2ab"]
_ALL = ["th_state", "th_ab"] + _H2 + ["th_cue", "th_brab", "th_brname", "th_ver"]
_CTRL = ["th_state", "th_ab"] + _H2 + ["th_brab", "th_brname", "th_ver"]
_BAND = ["th_state", "th_ab"] + _H2 + ["th_brab", "th_brname"]
_LINE = ["th_state", "th_ab"] + _H2
_WIDE = ["th_state", "th_ab"] + _H2 + ["th_brab"]
READS = {"clean": _ALL + ["th_h2foil"], J_CHAT: _ALL, J2449: _ALL, LL_ARM: _CTRL, "ll|24-49|chat": _CTRL, "dis|24-49|match|chat": _CTRL,
         "dis_s1|24-49|match|chat": _CTRL, "jin|29-49|k10|chat": _BAND, "jin|16-49|k10|chat": _BAND, "dis|29-59|kd4|chat": _LINE, "dis|29-59|kd8|chat": _LINE,
         "jin|16-59|k10|chat": _WIDE, J_RAW: _LINE, "jin|24-59|k10|chat": _WIDE, "mms|29-59|k10|raw": _LINE, "dis|29-59|kd2|chat": _LINE}
# two-container launch: container B measures these arms' text damage (J 24-49 is measured here too: its controls are matched to it)
TEXT_SKIP_C = [J_CHAT, J_RAW, LL_ARM, "jin|29-49|k10|chat", "jin|16-49|k10|chat", "jin|16-59|k10|chat", "jin|24-59|k10|chat"]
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


def _run20(model_key: str, stage: str, cfg: dict, hf_vol, res_vol) -> dict:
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
    out_path = Path(PATHS["results"]) / "lw600" / "run20" / model_key / f"{stage}{tag}" / "results.json"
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
    if cfg.get("load_kill"):  # budget watchdog: end the container if loading the model and the lens takes longer than load_kill seconds
        import threading

        def _kill():
            print(f"load watchdog: model load exceeded {cfg['load_kill']}s, exiting", flush=True)
            os._exit(3)

        wd = threading.Timer(float(cfg["load_kill"]), _kill)
        wd.daemon = True
        wd.start()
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

    result = {"lw600": "run20_chatmu", "model_key": model_key, "model_id": spec["model_id"], "lens_rev": lens_rev, "bands": BANDS, "stage": stage,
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
    for key, texts in (("raw", tt), ("chat", tc)):
        m_ = class_means(texts, np.arange(len(texts)) % 2, TX["mt"], TX["mr"], LAYERS)
        MU[key] = {l: v.mean(0, keepdim=True).expand(2, 3, D).contiguous() for l, v in m_.items()}
        del m_
    result["means"] = {"n_texts": len(pick), "chat_example": tc[0][-160:], "layers": [LAYERS[0], LAYERS[-1]],
                       "chat_vs_raw_rel": {str(l): [float((MU["chat"][l][0, c_] - MU["raw"][l][0, c_]).norm() / MU["raw"][l][0, c_].norm()) for c_ in range(3)]
                                           for l in (LAYERS[0], 29, 39, 49, 59) if l in MU["raw"]}}
    log(f"loaded {model_key} lens {lens_rev} in {t_load:.0f}s, d_model {D}, stage {stage}{tag}, parts {parts}; raw and chat means of {len(pick)} texts, "
        f"layers {LAYERS[0]}-{LAYERS[-1]}; chat vs raw mean distance (first, middle, last) L29 {[round(x, 3) for x in result['means']['chat_vs_raw_rel'].get('29', [])]}; "
        f"arms {[a['name'] for a in arms]}")

    # ---------------------------------------------------------------- text groups and clean references (raw and chat-wrapped, sub + rest)
    TS = {"prompts": tt, "fold": np.arange(len(tt)) % 2}
    sub_ix = list(range(0, len(tt), 3))
    rest_ix = [i for i in range(len(tt)) if i % 3 != 0]
    TXT = {"sub": tt, "rest": tt, "csub": tc, "crest": tc}
    TB, TREF = {}, {}
    t0 = time.time()
    for part, ix in (("sub", sub_ix), ("rest", rest_ix), ("csub", sub_ix), ("crest", rest_ix)):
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
        keep_items = set(int(i) for i in cfg["keep_items"]) if cfg.get("keep_items") is not None else set(int(i) for i in idx_run)
        for sn, S in aset.items():
            if sn == "fok":
                S["les_idx"] = [j for j, r in enumerate(S["rows"]) if r["kind"] == "fic" or int(r["idx"]) in keep_items]
            elif sn == "hard":
                S["les_idx"] = list(range(len(S["prompts"])))
            else:
                S["les_idx"] = [j for j, r in enumerate(S["rows"]) if int(r["item"]) in keep_items]
            S["max_new"] = NAME_MAX if sn == "a_name" else 1
            result["anomia"][sn] = {"read": S["read"], "rows": S["rows"], "conds": {}, "example": S["prompts"][0][-300:], "les_idx": S["les_idx"]}
        result["items"] = {"sha256": R5.items_sha(PATHS["items"]), "idx_run": idx_run, "fict_sha256": R5.items_sha(PATHS["fict"]), "n_fict": len(fic),
                           "keep_items": sorted(keep_items)}
        log("B sets (lesion arms / clean) " + ", ".join(f"{sn} {len(S['les_idx'])}/{len(S['prompts'])}" for sn, S in aset.items()))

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
        log(f"hop2: {len(h2r)} items ({result['hop2']['n_by_task']}), {len(h2skip)} skipped (description not in the question); e.g. "
            + "; ".join(h2[n_]["q"] for n_ in h2r[:2]))
        for sn, S in tset.items():
            result["th"][sn] = {"read": S["read"], "rows": S["rows"], "conds": {}, "example": S["prompts"][0][-300:] if S["prompts"] else ""}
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
        if a["mode"] == "ll":
            return LLOP.ll_edits(ops, R2, layers, k, attn, exclude, mu_, cls, fo, stats=stats)
        if a["mode"] == "rs":
            return [(l, R9C._rs_edit_u(ops, R2, l, k, M_RS, attn, exclude, mu_[l], cls, fo, TAU9A, jj(l), ops.atom_norms(l), stats=stats, pst=pst))
                    for l in layers]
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
            return {"margin": float(torch.logsumexp(lg[g], 0) - torch.logsumexp(lg[keep], 0)), "top": top, "top_gold": int(top in set(g))}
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
        la, lb = torch.logsumexp(lg[AB["A"]], 0), torch.logsumexp(lg[AB["B"]], 0)
        return {"z": float(la - lb), "mass": float(lg.log_softmax(-1)[ABI].exp().sum()), "top": top}

    EXC1: dict = {}

    def run_set(a, sn, S, stream, Q=None, pst=None):
        """Run 5's loop: greedy, the edit at every real position of every step, the intact top-10 recomputed each step (the step-0 one of a
        batch is the same for every arm and computed once). State readouts stop a row once its stated answer is complete (state_done)"""
        max_new = int(S["max_new"])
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
                lg, _ = lm.next_logits(b, edits=eds)
                lg = lg.float()
                if step == 0:
                    for j, i in enumerate(live):
                        out[i] = read0(S, i, lg[j])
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
                    if S["read"] == "name":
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

    def stated(a_):
        o = result["th"].get("th_state", {}).get("conds", {}).get(a_)
        if not o:
            return None
        return float(np.mean([score_state(r["text_raw"], th[int(i)]["answer"], th[int(i)]["accept"])["lenient"] for i, r in o.items()]))

    # ---------------------------------------------------------------- arms outer, readouts inner
    for a in arms:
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
        if a["mode"] == "clean":
            pass
        elif a_ in text_skip and not pre:
            log(f"text {a_} skipped (cfg text_skip: the other container measures it)")
        else:
            text_arm(a, Q=Q, pre=pre)
        todo = []
        if "B" in a["parts"] and "B" in parts:
            todo += [(sn, aset[sn], result["anomia"]) for sn in B_SETS if sn in aset]
        if "C" in a["parts"] and "C" in parts:
            todo += [(sn, tset[sn], result["th"]) for sn in C_SETS if sn in tset and (sn == "th_prod" or sn in READS.get(a_, C_SETS))]
        for sn, S, dst in todo:
            if time.time() - t_start > t_hard:
                result["skipped"].append([a_, sn])
                log(f"{a_} {sn} skipped (t_hard {t_hard:.0f}s)")
                continue
            t_s = time.time()
            pst = {} if a["mode"] == "rs" else None
            out, rm = run_set(a, sn, S, STREAMS[sn], Q=Q, pst=pst)
            if sn == "a_name":
                for i, o in out.items():
                    it = items[S["rows"][i]["item"]]
                    o["first"] = R5.first_word(o["text"])
                    o["correct"] = int(R5.name_correct(o["text"], it["accept"]))
            dst[sn]["conds"][a_] = {str(i): o for i, o in sorted(out.items())}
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
        log(f"{a_}: {time.time() - t_c:.0f}s" + (f", NAME greedy {np.mean([o['correct'] for o in nm.values()]):.3f}" if nm else "")
            + (f", stated lenient {sa:.3f}" if sa is not None else "")
            + (f", flip {tx['own']} {tx[tx['own']]['flip']:.4f}" if tx else ""))
        save()
    result["done"] = True
    save()
    log(f"saved {out_path}, wall {result['wall_s']/60:.1f} min, usd est {result['usd_est']:.2f}, skipped {len(result['skipped'])}")
    return json.loads(json.dumps(result, default=lambda o: o.item() if hasattr(o, "item") else (o.tolist() if hasattr(o, "tolist") else str(o))))


# ======================================================================================================= Modal app (Run 19a's image + wordfreq)
if modal is not None:
    app = modal.App(os.environ.get("LW600_APP20", "lw600-r20c"))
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
        .add_local_file(str(WS / POOL_REL), "/root/data/taskpool.json")
        .add_local_file(str(V1 / "data" / "induced_v1.json"), "/root/data/induced_v1.json")
        .add_local_dir(str(WS / "paper_A" / "data"), "/root/paperA_data")
        .add_local_file(str(_HERE.parent / "lesion_formats.py"), f"{CODE}/lesion_formats.py")
        .add_local_file(str(_HERE.parent / "lesion_answers.py"), f"{CODE}/lesion_answers.py")
        .add_local_file(str(_HERE.parent / "lesion_anomia.py"), f"{CODE}/lesion_anomia.py")
        .add_local_file(str(_HERE.parent / "run9c_lesion.py"), f"{CODE}/run9c_lesion.py")
        .add_local_file(str(_HERE.parent / "run9d_lesion.py"), f"{CODE}/run9d_lesion.py")
        .add_local_file(str(_HERE.parent / "run19_ll_operator.py"), f"{CODE}/run19_ll_operator.py")
        .add_local_file(str(WS / ITEMS_REL), PATHS["items"])
        .add_local_file(str(WS / FICT_REL), PATHS["fict"])
        .add_local_file(str(WS / TH_REL), PATHS["th"])
        .add_local_file(str(WS / TH_KEEP_REL), PATHS["th_keep"])
    )
    for _mk in ("qwen27",):
        _img = _img.add_local_file(str(WS / "paper_A" / "results" / f"{_mk}_necessity_disc.json"), f"{REF}/{_mk}_necessity_disc.json")
        _img = _img.add_local_file(str(WS / "paper_A" / "data" / f"mu_{_mk}.npy"), f"{REF}/mu_{_mk}.npy")
        for _s in range(4):
            _img = _img.add_local_file(str(V1 / "results" / "raw" / _mk / "jablate" / "default" / f"raw_s{_s}of4.npz"), f"{REF}/studyc/{_mk}/raw_s{_s}of4.npz")
    image = _img
    SECRETS = [modal.Secret.from_name("huggingface-secret")]

    @app.function(image=image, gpu="H100", volumes={"/cache": hf_vol, "/results": res_vol}, secrets=SECRETS,
                  timeout=60 * 60, startup_timeout=1200, memory=98304, cpu=8, scaledown_window=2)
    def run20(model_key: str, stage: str, cfg_json: str = "{}") -> dict:
        return _run20(model_key, stage, json.loads(cfg_json or "{}"), hf_vol, res_vol)
