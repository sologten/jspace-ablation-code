"""Run 49, Gemini judging, version 2 (CPU only). App lw600-r49g2, function `judge_all`.

Fixes the flaw of run49_gemini_judge.py: a transport failure (HTTP 429, 408, 5xx, timeout, connection error) is never
stored as a rating; the text stays in the queue. Seeds from the old state (r49g_<run_id>.json on the same volume, read
only) with VALID ratings only. Jobs run one after the other: patients (1 h), strong (5 h), primary (5 h).
The key is read from the Modal secret inside the container only, used only in the x-goog-api-key header, and is never
printed, logged, returned or stored. Logs hold counts and response-body snippets (key scrubbed), no headers, no requests.
"""
import json
import os
import re
import time
import urllib.error
import urllib.request

try:
    import modal
except ImportError:  # the offline CPU test runs without modal
    modal = None

APP_NAME = "lw600-r49g"
PRIMARY_MODEL = "gemini-2.5-flash"
FALLBACK_MODEL = "gemini-3.8-flash"
SECRET_NAME = "gemini-dec2026-solog"
# model order per judge; the first that answers a tiny test call is used
MODEL_ORDER = {"primary": ["gemini-2.5-flash", "gemini-3.8-flash"],
               "strong": ["gemini-4-hydrogen", "gemini-4-neon"]}
PROBE_MODELS = ["gemini-2.5-flash", "gemini-3.8-flash", "gemini-4-argon", "gemini-3.1-pro-preview",
                "gemini-4-hydrogen", "gemini-4-neon"]
MAX_TOKENS = {"primary": 8192, "strong": 32768}  # room for reasoning tokens
KEY_NAMES = ["GEMINI_API_KEY", "GOOGLE_API_KEY", "GEMINI_KEY", "GOOGLE_GENAI_API_KEY", "API_KEY"]

PATIENT_LABELS = ["no aphasia", "anomic", "conduction", "transcortical sensory", "Wernicke's", "transcortical motor",
                  "Broca's", "mixed transcortical", "global", "not classifiable as aphasia"]
PATIENT_KEYS = ["patient", "label", "reason", "fluency", "comprehension", "repetition", "naming"]
PATIENT_HEADING = r"^## Patient (P\d+)\s*$"  # how run49_analyze.py writes patients_blind.md
API_ROOT = "https://generativelanguage.googleapis.com/v1beta/models/"

KEYS = ["anomia", "abandoned_utterances", "empty_speech", "semantic_paraphasias", "phonemic_paraphasias",
        "neologisms", "jargon", "perseverations", "stereotypies_automatisms", "short_simplified_utterances",
        "omission_bound_morphemes", "omission_function_words", "paragrammatism", "false_starts", "retracing",
        "conduite_dapproche", "meaning_unclear", "off_topic", "overall_communication_impairment"]

# TAB's own JSON names (Appendix D.3), exactly as printed, -> our keys. Explicit table.
TAB_NAME_TO_KEY = {
    "Anomia": "anomia",
    "Abandoned utterances": "abandoned_utterances",
    "Empty speech": "empty_speech",
    "Semantic paraphasias": "semantic_paraphasias",
    "Phonemic paraphasias": "phonemic_paraphasias",
    "Neologisms": "neologisms",
    "Jargon": "jargon",
    "Perseverations": "perseverations",
    "Stereotypies and automatisms": "stereotypies_automatisms",
    "Short and simplified utterances": "short_simplified_utterances",
    "Omission of bound morphemes": "omission_bound_morphemes",
    "Omission of function words": "omission_function_words",
    "Paragrammatism": "paragrammatism",
    "False starts": "false_starts",
    "Retracing": "retracing",
    "Conduite d’approche": "conduite_dapproche",
    "Meaning unclear": "meaning_unclear",
    "Off-topic": "off_topic",
    "Overall communication impairment": "overall_communication_impairment",
}


def _canon(name):
    """Lenient spelling only: case, straight vs curly apostrophe, surrounding space. Nothing else is guessed."""
    return re.sub(r"\s+", " ", name.replace("’", "'").replace("‘", "'")).strip().lower()


_NAME_LOOKUP = {}
for _n, _k in TAB_NAME_TO_KEY.items():
    _NAME_LOOKUP[_canon(_n)] = _k
for _k in KEYS:
    _NAME_LOOKUP[_canon(_k)] = _k
assert len(TAB_NAME_TO_KEY) == 19 and set(TAB_NAME_TO_KEY.values()) == set(KEYS)


class ParseError(ValueError):
    pass


def parse_features(raw):
    """Model output -> {19 keys: 0/1}. Raises ParseError (with the reason) on anything else."""
    if not isinstance(raw, str) or not raw.strip():
        raise ParseError("empty output")
    dec = json.JSONDecoder()
    obj, last = None, "no JSON object found"
    for m in re.finditer(r"\{", raw):
        try:
            cand, _ = dec.raw_decode(raw[m.start():])
        except ValueError as e:
            last = "invalid JSON: %s" % e
            continue
        if isinstance(cand, dict):
            obj = cand
            break
    if obj is None:
        raise ParseError(last)
    out = {}
    for name, val in obj.items():
        key = _NAME_LOOKUP.get(_canon(str(name)))
        if key is None:
            raise ParseError("unknown feature name %r" % name)
        if key in out:
            raise ParseError("duplicate feature %r" % name)
        if isinstance(val, bool) or not isinstance(val, int) or val not in (0, 1):
            raise ParseError("value for %r is %r, not 0 or 1" % (name, val))
        out[key] = val
    missing = [k for k in KEYS if k not in out]
    if missing:
        raise ParseError("missing features: %s" % ", ".join(missing))
    return {k: out[k] for k in KEYS}


def find_key(environ):
    """-> (variable NAME, value). Order: KEY_NAMES, then any variable whose name contains GEMINI/GENAI/GOOGLE and KEY
    (alphabetical). Only the name may be reported; the value goes straight to the header."""
    for n in KEY_NAMES:
        if environ.get(n):
            return n, environ[n]
    for n in sorted(environ):
        u = n.upper()
        if "KEY" in u and any(w in u for w in ("GEMINI", "GENAI", "GOOGLE")) and environ[n]:
            return n, environ[n]
    raise RuntimeError("no API key variable found in the secret (tried %s, then names with GEMINI/GENAI/GOOGLE and KEY)"
                       % ", ".join(KEY_NAMES))


def split_patients(md, heading=PATIENT_HEADING):
    """patients_blind.md -> [{"id": "P1", "record": "<section text, heading included>"}, ...]. Splits on lines that
    match `heading` (one capture group = the patient code). Text before the first heading is dropped."""
    rx = re.compile(heading)
    out, cur = [], None
    for line in md.splitlines():
        m = rx.match(line)
        if m:
            cur = {"id": m.group(1), "lines": [line]}
            out.append(cur)
        elif cur is not None:
            cur["lines"].append(line)
    res = [{"id": c["id"], "record": "\n".join(c["lines"]).strip() + "\n"} for c in out]
    if len({r["id"] for r in res}) != len(res):
        raise ValueError("duplicate patient codes")
    return res


def parse_patient(raw, expected_code=None):
    """Model output -> dict with the 7 keys. The label must be one of the ten, spelled exactly."""
    if not isinstance(raw, str) or not raw.strip():
        raise ParseError("empty output")
    dec = json.JSONDecoder()
    obj = None
    for m in re.finditer(r"\{", raw):
        try:
            cand, _ = dec.raw_decode(raw[m.start():])
        except ValueError:
            continue
        if isinstance(cand, dict):
            obj = cand
            break
    if obj is None:
        raise ParseError("no JSON object found")
    missing = [k for k in PATIENT_KEYS if k not in obj]
    if missing:
        raise ParseError("missing keys: %s" % ", ".join(missing))
    if obj["label"] not in PATIENT_LABELS:
        raise ParseError("label %r is not one of the ten labels" % (obj["label"],))
    if expected_code is not None and obj["patient"] != expected_code:
        raise ParseError("patient is %r, expected %r" % (obj["patient"], expected_code))
    if not isinstance(obj["reason"], str) or not obj["reason"].strip():
        raise ParseError("reason is empty or not a string")
    if obj["fluency"] not in ("fluent", "non-fluent"):
        raise ParseError("fluency %r" % (obj["fluency"],))
    for k in ("comprehension", "repetition", "naming"):
        if obj[k] not in ("good", "poor"):
            raise ParseError("%s %r" % (k, obj[k]))
    return {k: obj[k] for k in PATIENT_KEYS}


def build_request(system_text, user_text, max_output_tokens=8192, temperature=True):
    cfg = {"responseMimeType": "application/json", "maxOutputTokens": max_output_tokens}
    if temperature:
        cfg["temperature"] = 0
    return {
        "systemInstruction": {"parts": [{"text": system_text}]},
        "contents": [{"role": "user", "parts": [{"text": user_text}]}],
        "generationConfig": cfg,
    }


def build_user_text(prompt, text):
    return "Prompt given to the writer:\n%s\n\nText to rate:\n%s" % (prompt, text)


# ===================================================================================================================
# v2: transport failures are never ratings. Everything above this line is copied unchanged from run49_gemini_judge.py
# (constants, key lookup, parsers, request builder); everything below is new.
# ===================================================================================================================
import random  # noqa: E402

APP_NAME = "lw600-r49g2"
STATE_VOLUME = "lw600-r49g-state"
STATE_PREFIX = "r49g2_"   # new state files on the same volume
OLD_PREFIX = "r49g_"      # the old state files, read only
WAIT_CAP_S = 900.0        # one wait never exceeds 15 minutes
MIN_429_WAIT_S = 60.0
PARSE_RETRIES = 2         # a parseable answer is retried up to twice (3 attempts), then stored as invalid
WALL_S = {"patients": 3600.0, "strong": 18000.0, "primary": 18000.0}  # per job wall-clock limits
JOB_ORDER = ["patients", "strong", "primary"]
FUNCTION_TIMEOUT_S = int(sum(WALL_S.values()) + 900)


def is_transport(status):
    """HTTP 429, 408, 5xx, or status 0 (timeout, connection error). Never a rating."""
    return status in (0, 408, 429) or 500 <= status <= 599


class Deadline(Exception):
    """The job's wall-clock limit was reached. State is saved; the job is resumable."""


class JobAbort(Exception):
    """A non-transport error that is not about one text (bad key, no permission, model not found)."""


def urllib_post(url, headers, body, timeout=120):
    """-> (status, response text, Retry-After seconds or None). Never raises on HTTP status."""
    req = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"), headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.read().decode("utf-8", "replace"), None
    except urllib.error.HTTPError as e:
        ra = None
        try:
            v = e.headers.get("Retry-After") if e.headers else None
            ra = float(v) if v else None
        except (TypeError, ValueError):
            ra = None
        return e.code, e.read().decode("utf-8", "replace"), ra
    except Exception as e:  # noqa: BLE001  network error: status 0
        return 0, "%s: %s" % (type(e).__name__, e), None


class Judge2:
    def __init__(self, api_key, post=urllib_post, sleep=time.sleep, now=time.monotonic, rng=random.random,
                 pace_s=2.0, log=print, deadline=None, wait_cap_s=WAIT_CAP_S, parse_retries=PARSE_RETRIES):
        self._key = api_key
        self.post, self.sleep, self.now, self.rng = post, sleep, now, rng
        self.pace_s, self.log, self.wait_cap_s, self.parse_retries = pace_s, log, wait_cap_s, parse_retries
        self.deadline = deadline if deadline is not None else float("inf")
        self._last_call = None
        self.usage = {"promptTokenCount": 0, "candidatesTokenCount": 0, "thoughtsTokenCount": 0, "totalTokenCount": 0}
        self.n_http = 0
        self.n_ok = 0
        self.transport_counts = {}   # str(status) -> count, this invocation
        self.last_transport = None   # {"status", "message"} (response body, key scrubbed, first 300 chars)
        self.no_temp = set()

    def scrub(self, s):
        return s.replace(self._key, "[REDACTED]") if self._key else s

    def _pace(self):
        if self._last_call is not None:
            wait = self.pace_s - (self.now() - self._last_call)
            if wait > 0:
                self.sleep(wait)
        self._last_call = self.now()

    def _post_once(self, model, body):
        self._pace()
        self.n_http += 1
        headers = {"Content-Type": "application/json", "x-goog-api-key": self._key}
        status, text, ra = self.post(API_ROOT + model + ":generateContent", headers, body)
        if status == 200:
            self.n_ok += 1
        return status, self.scrub(text), ra

    def wait_for(self, k, status, text, retry_after):
        """Wait before retry number k (1, 2, ...) after a transport failure. Exponential with jitter, honours
        Retry-After and a retryDelay in the body, at least 60 s after a 429, never more than wait_cap_s."""
        w = 15.0 * (2 ** min(k - 1, 10))
        if status == 429:
            w = max(w, MIN_429_WAIT_S)
        if retry_after:
            w = max(w, retry_after)
        m = re.search(r'"retryDelay":\s*"([0-9.]+)s"', text or "")
        if m:
            w = max(w, float(m.group(1)) + 1)
        w *= 1.0 + 0.25 * self.rng()
        w = min(w, self.wait_cap_s)
        if status == 429:
            w = max(w, MIN_429_WAIT_S)
        return w

    def _call(self, model, body):
        """One logical call. Transport failures are waited out until the deadline; they are never returned.
        -> (status, text) with a non-transport status. Raises Deadline."""
        k = 0
        while True:
            if self.now() >= self.deadline:
                raise Deadline()
            status, text, ra = self._post_once(model, body)
            if not is_transport(status):
                return status, text
            k += 1
            self.transport_counts[str(status)] = self.transport_counts.get(str(status), 0) + 1
            msg = text[:300].replace("\n", " ")
            self.last_transport = {"status": status, "message": msg}
            if k == 1 or k % 10 == 0:
                self.log("transport failure HTTP %s (retry %d): %s" % (status, k, msg))
            w = self.wait_for(k, status, text, ra)
            remaining = self.deadline - self.now()
            if w >= remaining:
                self.sleep(max(remaining, 0))
                raise Deadline()
            self.sleep(w)

    def call(self, model, body):
        cfg = body.get("generationConfig", {})
        if model in self.no_temp and "temperature" in cfg:
            cfg = {k: v for k, v in cfg.items() if k != "temperature"}
            body = {**body, "generationConfig": cfg}
        status, text = self._call(model, body)
        if status == 400 and "temperature" in cfg and "temperature" in text.lower():
            self.log("model %s rejected temperature; retrying without it" % model)
            self.no_temp.add(model)
            cfg = {k: v for k, v in cfg.items() if k != "temperature"}
            status, text = self._call(model, {**body, "generationConfig": cfg})
        low = text.lower()
        if status in (401, 403, 404) or (status == 400 and "api key" in low):
            raise JobAbort("HTTP %s: %s" % (status, text[:300].replace("\n", " ")))
        return status, text

    @staticmethod
    def extract_text(resp_text):
        try:
            r = json.loads(resp_text)
        except ValueError:
            return None, "response is not JSON: %s" % resp_text[:200], {}
        usage = r.get("usageMetadata") or {}
        cands = r.get("candidates") or []
        if not cands:
            return None, "no candidates; promptFeedback=%s" % json.dumps(r.get("promptFeedback")), usage
        c = cands[0]
        parts = ((c.get("content") or {}).get("parts")) or []
        txt = "".join(p.get("text", "") for p in parts if not p.get("thought"))
        if not txt:
            return None, "empty candidate; finishReason=%s" % c.get("finishReason"), usage
        return txt, c.get("finishReason"), usage

    def _add_usage(self, usage):
        for k in self.usage:
            v = usage.get(k)
            if isinstance(v, int):
                self.usage[k] += v

    def rate_one(self, model, system_text, item, max_output_tokens=8192, kind="features"):
        """-> {id, features|None, raw, attempts, error}. Transport failures are waited out inside call() and do not
        count as attempts. An answer that cannot be parsed is retried up to parse_retries times, then returned as
        invalid (features None), which is a real failure of the judge."""
        if kind == "patient":
            user_text = item["record"]
            parse = lambda raw: parse_patient(raw, item["id"])  # noqa: E731
        else:
            user_text = build_user_text(item["prompt"], item["text"])
            parse = parse_features
        body = build_request(system_text, user_text, max_output_tokens)
        raw, err, features = "", None, None
        attempts = 0
        for attempts in range(1, self.parse_retries + 2):
            status, text = self.call(model, body)
            if status != 200:  # a non-transport, non-fatal HTTP error about this request (for example another 400)
                raw, err = "HTTP %s: %s" % (status, text[:500]), "http %s" % status
                continue
            out, reason, usage = self.extract_text(text)
            self._add_usage(usage)
            if out is None:
                raw, err = "", reason
                continue
            raw = out
            try:
                features = parse(out)
                err = None
                break
            except ParseError as e:
                err = str(e)
        return {"id": item["id"], "features": features, "raw": raw, "attempts": attempts, "error": err}


def seed_state(old, items, kind):
    """New state from the old one: keep the model choice and VALID ratings only (re-validated by the parser)."""
    ids = {it["id"] for it in items}
    parse = (lambda r, i: parse_patient(r, i)) if kind == "patient" else (lambda r, i: parse_features(r))
    done, n_old, dropped_invalid, dropped_other = {}, 0, 0, 0
    for tid, res in ((old or {}).get("done") or {}).items():
        n_old += 1
        if tid not in ids:
            dropped_other += 1
            continue
        if res.get("features") is None:
            dropped_invalid += 1  # not trusted: may be a transport failure stored as a rating; it goes back in the queue
            continue
        try:
            feats = parse(res.get("raw"), tid)
        except ParseError:
            dropped_invalid += 1
            continue
        done[tid] = {"id": tid, "features": feats, "raw": res["raw"], "attempts": res.get("attempts", 1), "error": None}
    return {"model": (old or {}).get("model"), "model_reason": (old or {}).get("model_reason"),
            "no_temp": list((old or {}).get("no_temp") or []), "usage": dict((old or {}).get("usage") or {}),
            "done": done, "transport_counts": {}, "last_transport": None, "key_variable_name": None,
            "seeded": {"n_old_done": n_old, "n_valid_kept": len(done), "n_old_not_kept": dropped_invalid + dropped_other}}


def count_state(state, items):
    ids = [it["id"] for it in items]
    done = state["done"]
    valid = sum(1 for i in ids if i in done and done[i]["features"] is not None)
    invalid = sum(1 for i in ids if i in done and done[i]["features"] is None)
    return {"n_texts": len(ids), "n_valid": valid, "n_invalid": invalid, "n_pending": len(ids) - valid - invalid}


def run_job(items, system_text, api_key, store, old_store=None, kind="features", max_output_tokens=8192,
            wall_s=3600.0, pace_s=2.0, post=urllib_post, sleep=time.sleep, now=time.monotonic, rng=random.random,
            log=print, name=""):
    """Rate the items that have no final result yet, until done or until wall_s runs out. Saves after every text.
    Returns counts only (no ratings, no raw text)."""
    ids = [it["id"] for it in items]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate text ids")
    j = Judge2(api_key, post=post, sleep=sleep, now=now, rng=rng, pace_s=pace_s, log=log, deadline=now() + wall_s)
    state = store.load()
    if state is None:
        state = seed_state(old_store.load() if old_store else None, items, kind)
        store.save(state)
        log("%s: seeded %s" % (name, json.dumps(state["seeded"])))
    base_transport = dict(state.get("transport_counts") or {})
    base_usage = dict(state.get("usage") or {})
    status, abort = "complete", None
    n_resumed = len(state["done"])
    if not state.get("model"):
        status, abort = "aborted", "no model recorded in the old state"
    else:
        j.no_temp = set(state.get("no_temp") or [])
        for it in items:
            if it["id"] in state["done"]:
                continue
            try:
                res = j.rate_one(state["model"], system_text, it, max_output_tokens, kind)
            except Deadline:
                status = "deadline"
                break
            except JobAbort as e:
                status, abort = "aborted", str(e)
                break
            state["done"][it["id"]] = res
            state["usage"] = {k: base_usage.get(k, 0) + v for k, v in j.usage.items()}
            state["transport_counts"] = {s: base_transport.get(s, 0) + j.transport_counts.get(s, 0)
                                         for s in set(base_transport) | set(j.transport_counts)}
            state["last_transport"] = j.last_transport or state.get("last_transport")
            store.save(state)
            c = count_state(state, items)
            log("%s: rated %s %s (valid %d, invalid %d, pending %d)" % (
                name, it["id"], "ok" if res["features"] else "INVALID", c["n_valid"], c["n_invalid"], c["n_pending"]))
    state["no_temp"] = sorted(j.no_temp | set(state.get("no_temp") or []))
    state["transport_counts"] = {s: base_transport.get(s, 0) + j.transport_counts.get(s, 0)
                                 for s in set(base_transport) | set(j.transport_counts)}
    state["last_transport"] = j.last_transport or state.get("last_transport")
    state["status"] = status
    state["abort"] = abort
    state["usage"] = {k: base_usage.get(k, 0) + v for k, v in j.usage.items()}
    store.save(state)
    out = {"name": name, "status": status, "abort": abort, "model": state.get("model"),
           "n_resumed_from_state": n_resumed, "http_calls": j.n_http, "http_200": j.n_ok,
           "transport_this_invocation": dict(j.transport_counts),
           "last_transport": j.last_transport}
    out.update(count_state(state, items))
    return out


class DirStore:
    """JSON state file on the volume (or a temp dir in tests). No key is ever passed to it."""

    def __init__(self, directory, run_id, prefix=STATE_PREFIX, commit=lambda: None):
        self.path = os.path.join(directory, "%s%s.json" % (prefix, run_id))
        self.commit = commit

    def load(self):
        if os.path.exists(self.path):
            with open(self.path, encoding="utf-8") as f:
                return json.load(f)
        return None

    def save(self, state):
        tmp = self.path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(state, f, ensure_ascii=False)
        os.replace(tmp, self.path)
        self.commit()


def run_all(jobs, api_key, state_dir, commit=lambda: None, **kw):
    """The three jobs one after the other, in the order given (patients, strong, primary)."""
    out = []
    for job in jobs:
        store = DirStore(state_dir, job["run_id"], STATE_PREFIX, commit)
        old_store = DirStore(state_dir, job["run_id"], OLD_PREFIX)
        out.append(run_job(job["items"], job["system_text"], api_key, store, old_store, kind=job["kind"],
                           max_output_tokens=job["max_output_tokens"], wall_s=job["wall_s"], name=job["name"], **kw))
    return out


if modal is not None:
    app = modal.App(APP_NAME)
    vol = modal.Volume.from_name(STATE_VOLUME, create_if_missing=True)
    _secrets = [modal.Secret.from_name(SECRET_NAME)]

    @app.function(cpu=0.25, memory=256, timeout=FUNCTION_TIMEOUT_S, secrets=_secrets, volumes={"/state": vol})
    def judge_all(jobs, pace_s=2.0):
        """jobs: list of {"name","kind","run_id","items","system_text","max_output_tokens","wall_s"}, run in order.
        Returns counts only. State goes to /state/r49g2_<run_id>.json after every text."""
        vol.reload()
        name, api_key = find_key(os.environ)
        print("key variable used:", name)  # the NAME only
        res = run_all(jobs, api_key, "/state", commit=vol.commit, pace_s=pace_s)
        for r in res:
            s = DirStore("/state", [j for j in jobs if j["name"] == r["name"]][0]["run_id"], STATE_PREFIX, vol.commit)
            st = s.load()
            st["key_variable_name"] = name
            s.save(st)
        return {"key_variable_name": name, "jobs": res}
