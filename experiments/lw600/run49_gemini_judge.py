"""Run 49: Gemini judge on Modal (CPU only). App lw600-r49g, function `judge`.

Reads the key GEMINI_API_KEY from the Modal secret `gemini-api` inside the container only. The key is never printed,
logged, returned, written to the state volume or put in a URL (header x-goog-api-key). HTTP errors are logged as status
code + response body only, with the key string scrubbed from the body.

Deploy:  modal deploy experiments/lw600/run49_gemini_judge.py
Probe:   modal run experiments/lw600/run49_gemini_judge.py::probe_main     (one tiny call per model)
Start:   python3 experiments/lw600/run49_gemini_launch.py start primary|strong|patients   (then `fetch ...`)

REST format used: https://ai.google.dev/api/generate-content
  POST https://generativelanguage.googleapis.com/v1beta/models/<model>:generateContent
  body {"systemInstruction": {"parts": [{"text": ...}]}, "contents": [{"role": "user", "parts": [{"text": ...}]}],
        "generationConfig": {"temperature": 0, "responseMimeType": "application/json", "maxOutputTokens": N}}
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


def urllib_post(url, headers, body, timeout=120):
    """-> (status, response text). Never raises on HTTP status."""
    req = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"), headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8", "replace")
    except Exception as e:  # network error: report as status 0, no headers involved
        return 0, "%s: %s" % (type(e).__name__, e)


class Judge:
    def __init__(self, api_key, post=urllib_post, sleep=time.sleep, now=time.monotonic, pace_s=1.0,
                 max_rate_retries=8, rate_wait_s=30.0, parse_retries=2, log=print):
        self._key = api_key
        self.post, self.sleep, self.now = post, sleep, now
        self.pace_s, self.max_rate_retries, self.rate_wait_s = pace_s, max_rate_retries, rate_wait_s
        self.parse_retries = parse_retries
        self.log = log
        self._last_call = None
        self.usage = {"promptTokenCount": 0, "candidatesTokenCount": 0, "thoughtsTokenCount": 0,
                      "totalTokenCount": 0}
        self.n_http = 0
        self.no_temp = set()  # models that rejected temperature; calls to them go without it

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
        status, text = self.post(API_ROOT + model + ":generateContent", headers, body)
        return status, self.scrub(text)

    def call(self, model, body):
        """Temperature handling around _call: if a model answers HTTP 400 naming temperature, retry once without it
        and remember that for the model (self.no_temp)."""
        cfg = body.get("generationConfig", {})
        if model in self.no_temp and "temperature" in cfg:
            body = {**body, "generationConfig": {k: v for k, v in cfg.items() if k != "temperature"}}
            cfg = body["generationConfig"]
        status, text = self._call(model, body)
        if status == 400 and "temperature" in cfg and "temperature" in text.lower():
            self.log("model %s rejected temperature; retrying without it" % model)
            self.no_temp.add(model)
            body = {**body, "generationConfig": {k: v for k, v in cfg.items() if k != "temperature"}}
            status, text = self._call(model, body)
        return status, text

    def _call(self, model, body):
        """One logical call with rate-limit handling. -> (status, text). Gives up (returns the 429/5xx) after
        max_rate_retries waits."""
        status, text = 0, ""
        for i in range(self.max_rate_retries + 1):
            status, text = self._post_once(model, body)
            if status in (429, 500, 502, 503, 504, 0):
                self.log("HTTP %s from %s (wait %d/%d): %s" % (status, model, i + 1, self.max_rate_retries,
                                                              text[:300].replace("\n", " ")))
                if i < self.max_rate_retries:
                    wait = self.rate_wait_s
                    m = re.search(r'"retryDelay":\s*"([0-9.]+)s"', text)
                    if m:
                        wait = max(wait, float(m.group(1)) + 1)
                    self.sleep(wait)
                    continue
            return status, text
        return status, text

    @staticmethod
    def extract_text(resp_text):
        """Response JSON text -> (output text or None, reason if none, usage dict)."""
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

    def choose_model(self, models, max_output_tokens=64):
        """One tiny call per model in order. The first that answers HTTP 200 is used. A model answering 400/403/404
        is 'not callable' and the next is tried; if none is callable, stop loudly. Rate limits are waited out and
        never taken as 'not callable'. -> (model, reason)."""
        why = []
        for model in models:
            status, text = self.call(model, build_request("Reply with the word OK.", "Say OK.", max_output_tokens))
            if status == 200:
                note = "" if not why else "; earlier models not callable: " + " | ".join(why)
                if model in self.no_temp:
                    note += "; %s rejected temperature, so it runs without it" % model
                return model, "%s answered the tiny test call (HTTP 200)%s" % (model, note)
            msg = "HTTP %s from %s: %s" % (status, model, text[:300].replace("\n", " "))
            if status in (400, 403, 404):
                why.append(msg)
                continue
            raise RuntimeError("test call failed and is not a model-availability error. " + msg)
        raise RuntimeError("no model callable. " + " | ".join(why))

    def probe(self, models):
        """One tiny call per model, temperature 0 first. -> list of dicts (no key, no headers)."""
        out = []
        for model in models:
            body = build_request("Reply with the single word ok.", "Reply with the single word ok.", 1024)
            status, text = self.call(model, body)
            rec = {"model": model, "callable": status == 200, "status": status,
                   "temperature_0_accepted": None, "message": None, "output": None, "usage": None,
                   "temperature_dropped_to_work": model in self.no_temp}
            try:
                r = json.loads(text)
            except ValueError:
                r = {}
            if status == 200:
                rec["temperature_0_accepted"] = model not in self.no_temp
                o, fr, usage = self.extract_text(text)
                rec["output"] = (o or "")[:80]
                rec["finishReason"] = fr
                rec["usage"] = {k: usage.get(k) for k in ("promptTokenCount", "candidatesTokenCount",
                                                           "thoughtsTokenCount", "totalTokenCount")}
            else:
                rec["message"] = self.scrub(str(((r.get("error") or {}).get("message")) or text[:300]))
                if model in self.no_temp:
                    rec["temperature_0_accepted"] = False
            out.append(rec)
        return out

    def rate_one(self, model, system_text, item, max_output_tokens=8192, kind="features"):
        """-> {id, features|None, raw, attempts, error}. Up to 1 + parse_retries attempts that yield parsable output.
        kind "features": item has prompt and text; `features` is the 19-key dict.
        kind "patient": item has id and record; `features` holds the parsed 7-key patient object."""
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
            if status != 200:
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


def run(items, system_text, api_key, store, post=urllib_post, sleep=time.sleep, now=time.monotonic, pace_s=1.0,
        log=print, models=None, max_output_tokens=8192, kind="features", max_rate_retries=8, rate_wait_s=30.0):
    """Core loop. `store` has load() -> {"model", "model_reason", "done": {id: result}} and save(state).
    Continues from whatever the store holds. Returns the summary dict."""
    ids = [it["id"] for it in items]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate text ids")
    j = Judge(api_key, post=post, sleep=sleep, now=now, pace_s=pace_s, log=log, max_rate_retries=max_rate_retries,
              rate_wait_s=rate_wait_s)
    state = store.load() or {"model": None, "model_reason": None, "done": {}, "usage": {}}
    if state.get("model") is None:
        state["model"], state["model_reason"] = j.choose_model(models or MODEL_ORDER["primary"])
        state["no_temp"] = sorted(j.no_temp)
        store.save(state)
    model = state["model"]
    j.no_temp = set(state.get("no_temp") or [])
    base_usage = dict(state.get("usage") or {})
    n_resumed = 0
    for it in items:
        if it["id"] in state["done"]:
            n_resumed += 1
            continue
        res = j.rate_one(model, system_text, it, max_output_tokens, kind)
        state["done"][it["id"]] = res
        state["usage"] = {k: base_usage.get(k, 0) + v for k, v in j.usage.items()}
        store.save(state)
        log("rated %s attempts=%d %s" % (it["id"], res["attempts"], "ok" if res["features"] else "INVALID " + str(res["error"])))
    results = [state["done"][i] for i in ids]
    valid = sum(1 for r in results if r["features"] is not None)
    store.save(state)
    return {"model": model, "model_reason": state["model_reason"], "n_texts": len(items), "n_valid": valid,
            "n_invalid": len(items) - valid, "n_resumed_from_state": n_resumed, "http_calls_this_invocation": j.n_http,
            "usage_this_invocation": dict(j.usage), "usage_total": state.get("usage"), "pace_s": pace_s,
            "temperature_dropped": sorted(j.no_temp), "results": results}


class DirStore:
    """JSON state file in a directory (the Modal volume, or a temp dir in tests). Holds model name and the ratings
    only; the API key is never passed to it."""

    def __init__(self, directory, run_id, commit=lambda: None):
        self.path = os.path.join(directory, "r49g_%s.json" % run_id)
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


if modal is not None:
    app = modal.App(APP_NAME)
    vol = modal.Volume.from_name("lw600-r49g-state", create_if_missing=True)
    _secrets = [modal.Secret.from_name(SECRET_NAME)]

    @app.function(cpu=0.25, timeout=7200, secrets=_secrets, volumes={"/state": vol})
    def judge(items, system_text, run_id, pace_s=1.0, which="primary"):
        """items: list of {"id","prompt","text"}. which: "primary" or "strong" (model order and token limit).
        run_id names the state file, so a second call with the same run_id continues where the first stopped."""
        name, api_key = find_key(os.environ)
        print("key variable used:", name)  # the NAME only
        store = DirStore("/state", run_id, commit=vol.commit)
        res = run(items, system_text, api_key, store, pace_s=pace_s, models=MODEL_ORDER[which],
                  max_output_tokens=MAX_TOKENS[which])
        res["key_variable_name"] = name
        return res

    @app.function(cpu=0.25, timeout=7200, secrets=_secrets, volumes={"/state": vol})
    def patients(items, system_text, run_id, pace_s=1.0):
        """items: list of {"id": "P1", "record": "..."}; strong model order; patient JSON validated."""
        name, api_key = find_key(os.environ)
        print("key variable used:", name)
        store = DirStore("/state", run_id, commit=vol.commit)
        res = run(items, system_text, api_key, store, pace_s=pace_s, models=MODEL_ORDER["strong"],
                  max_output_tokens=MAX_TOKENS["strong"], kind="patient")
        res["key_variable_name"] = name
        return res

    @app.function(cpu=0.25, timeout=600, secrets=_secrets)
    def probe(models=None, pace_s=1.0, per_model_deadline_s=200):
        """One tiny call per model (models in parallel threads, each with a hard deadline). Returns per model:
        callable, status, message, temperature acceptance, usage."""
        import concurrent.futures
        import functools
        name, api_key = find_key(os.environ)
        models = models or PROBE_MODELS
        post = functools.partial(urllib_post, timeout=60)
        ex = concurrent.futures.ThreadPoolExecutor(max_workers=len(models))
        futs = {m: ex.submit(lambda mm=m: Judge(api_key, post=post, pace_s=pace_s, max_rate_retries=2,
                                                 rate_wait_s=10.0).probe([mm])[0]) for m in models}
        out = []
        for m in models:
            try:
                out.append(futs[m].result(timeout=per_model_deadline_s))
            except Exception as e:  # noqa: BLE001  (timeout or crash of one model's probe)
                out.append({"model": m, "callable": None, "status": None,
                            "message": "probe did not finish: %s" % type(e).__name__})
        return {"key_variable_name": name, "models": out}

    @app.local_entrypoint()
    def probe_main():
        print(json.dumps(probe.remote(), indent=1))
