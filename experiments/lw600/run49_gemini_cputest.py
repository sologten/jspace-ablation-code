"""Offline test of run49_gemini_judge.py and run49_gemini_launch.py. Fake HTTP, no network, no modal needed.
Run:  /usr/bin/python3 experiments/lw600/run49_gemini_cputest.py"""
import importlib.util
import json
import os
import sys
import tempfile
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent


def load(name, fname):
    spec = importlib.util.spec_from_file_location(name, HERE / fname)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


J = load("r49g", "run49_gemini_judge.py")
L = load("r49l", "run49_gemini_launch.py")

FAKE_KEY = "FAKEKEY-abc123-NOT-REAL"
GOOD = {n: 0 for n in J.TAB_NAME_TO_KEY}
GOOD["Anomia"] = 1
GOOD_TXT = json.dumps(GOOD, ensure_ascii=False)
SYS = "SYSTEM PROMPT TEXT"


def resp(text, usage=None):
    return json.dumps({"candidates": [{"content": {"parts": [{"text": text}]}, "finishReason": "STOP"}],
                       "usageMetadata": usage or {"promptTokenCount": 10, "candidatesTokenCount": 5,
                                                  "thoughtsTokenCount": 2, "totalTokenCount": 17}})


class Fake:
    """Scripted HTTP layer. script: function(call_no, model, body) -> (status, text)."""

    def __init__(self, script):
        self.script, self.calls, self.sleeps = script, [], []

    def post(self, url, headers, body, timeout=120):
        model = url.split("/models/")[1].split(":")[0]
        self.calls.append((url, dict(headers), body, model))
        return self.script(len(self.calls), model, body)

    def sleep(self, s):
        self.sleeps.append(s)


class MemStore:
    def __init__(self):
        self.state = None
        self.saves = 0

    def load(self):
        return json.loads(json.dumps(self.state)) if self.state else None

    def save(self, st):
        self.state = json.loads(json.dumps(st))
        self.saves += 1


def items(n, prefix="t"):
    return [{"id": "%s%d" % (prefix, i), "prompt": "P%d" % i, "text": "text number %d" % i} for i in range(n)]


def always_good(n, model, body):
    return 200, resp(GOOD_TXT)


TESTS = []


def test(f):
    TESTS.append(f)
    return f


@test
def mapping_table():
    assert len(J.TAB_NAME_TO_KEY) == 19 and set(J.TAB_NAME_TO_KEY.values()) == set(J.KEYS) and len(J.KEYS) == 19
    assert J.KEYS == L.KEYS
    f = J.parse_features(GOOD_TXT)
    assert list(f) == J.KEYS and f["anomia"] == 1 and sum(f.values()) == 1
    assert J.parse_features(GOOD_TXT.replace("’", "'"))["conduite_dapproche"] == 0  # straight apostrophe ok
    snake = json.dumps({k: 1 for k in J.KEYS})
    assert all(v == 1 for v in J.parse_features(snake).values())  # our own keys also accepted


@test
def parse_bad_and_messy():
    assert J.parse_features("Here is the result:\n```json\n" + GOOD_TXT + "\n```\nHope this helps {x}")["anomia"] == 1
    d = dict(GOOD)
    d.pop("Jargon")
    for bad, why in [(json.dumps(d), "missing features: jargon"),
                     (json.dumps({**GOOD, "Anomia": 2}), "not 0 or 1"),
                     (json.dumps({**GOOD, "Anomia": True}), "not 0 or 1"),
                     (json.dumps({**GOOD, "Anomia": "1"}), "not 0 or 1"),
                     (json.dumps({**GOOD, "Anomia": 0.5}), "not 0 or 1"),
                     (json.dumps({**GOOD, "Extra thing": 0}), "unknown feature name"),
                     (json.dumps({**GOOD, "Anomia": 1, "anomia": 0}), "duplicate"),
                     ("no json here", "no JSON object"), ("", "empty"), ("{\"Anomia\": 1,", "invalid JSON"),
                     ("[1,2,3]", "no JSON object")]:
        try:
            J.parse_features(bad)
        except J.ParseError as e:
            assert why in str(e), (bad, str(e))
        else:
            raise AssertionError("accepted: %r" % bad)


@test
def request_format_and_secrecy():
    fk = Fake(always_good)
    store = MemStore()
    its = items(2)
    res = J.run(its, SYS, FAKE_KEY, store, post=fk.post, sleep=fk.sleep, now=lambda: 0.0, pace_s=0, log=lambda *a: None)
    assert res["model"] == "gemini-2.5-flash" and res["n_valid"] == 2
    url, headers, body, model = fk.calls[-1]
    assert url == "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent"
    assert headers["x-goog-api-key"] == FAKE_KEY and FAKE_KEY not in url
    assert body["generationConfig"]["temperature"] == 0 and body["generationConfig"]["responseMimeType"] == "application/json"
    assert body["systemInstruction"]["parts"][0]["text"] == SYS
    u = body["contents"][0]["parts"][0]["text"]
    assert u == "Prompt given to the writer:\nP1\n\nText to rate:\ntext number 1"
    assert "t1" not in u and body["contents"][0]["role"] == "user"
    assert FAKE_KEY not in json.dumps(res) and FAKE_KEY not in json.dumps(store.state)
    assert res["pace_s"] == 0 and res["usage_this_invocation"]["totalTokenCount"] == 34  # two rated texts (tiny test call not counted)


@test
def key_scrubbed_from_error_body():
    logs = []
    fk = Fake(lambda n, m, b: (400, "API key not valid: %s" % FAKE_KEY) if n == 1 else (200, resp(GOOD_TXT)))
    j = J.Judge(FAKE_KEY, post=fk.post, sleep=fk.sleep, now=lambda: 0.0, pace_s=0, log=logs.append)
    st, tx = j.call("m", {})
    assert FAKE_KEY not in tx and "[REDACTED]" in tx


@test
def retry_count():
    # garbage x3 -> invalid after exactly 3 attempts (1 + 2 retries)
    fk = Fake(lambda n, m, b: (200, resp("I cannot do that")))
    j = J.Judge(FAKE_KEY, post=fk.post, sleep=fk.sleep, now=lambda: 0.0, pace_s=0, log=lambda *a: None)
    r = j.rate_one("m", SYS, items(1)[0])
    assert r["features"] is None and r["attempts"] == 3 and len(fk.calls) == 3 and "no JSON" in r["error"]
    assert r["raw"] == "I cannot do that"
    # garbage, then missing key, then good -> ok on attempt 3
    d = dict(GOOD)
    d.pop("Jargon")
    seq = [resp("blah"), resp(json.dumps(d)), resp(GOOD_TXT)]
    fk = Fake(lambda n, m, b: (200, seq[n - 1]))
    j = J.Judge(FAKE_KEY, post=fk.post, sleep=fk.sleep, now=lambda: 0.0, pace_s=0, log=lambda *a: None)
    r = j.rate_one("m", SYS, items(1)[0])
    assert r["features"] is not None and r["attempts"] == 3
    # good first time -> 1 attempt
    fk = Fake(always_good)
    j = J.Judge(FAKE_KEY, post=fk.post, sleep=fk.sleep, now=lambda: 0.0, pace_s=0, log=lambda *a: None)
    assert j.rate_one("m", SYS, items(1)[0])["attempts"] == 1
    # empty candidate (blocked) counts as an attempt and is invalid
    blocked = json.dumps({"promptFeedback": {"blockReason": "SAFETY"}})
    fk = Fake(lambda n, m, b: (200, blocked))
    j = J.Judge(FAKE_KEY, post=fk.post, sleep=fk.sleep, now=lambda: 0.0, pace_s=0, log=lambda *a: None)
    r = j.rate_one("m", SYS, items(1)[0])
    assert r["features"] is None and r["attempts"] == 3 and "SAFETY" in r["error"]


@test
def rate_limit_and_pacing():
    body429 = json.dumps({"error": {"code": 429, "details": [{"retryDelay": "41s"}]}})
    fk = Fake(lambda n, m, b: (429, body429) if n <= 2 else (200, resp(GOOD_TXT)))
    j = J.Judge(FAKE_KEY, post=fk.post, sleep=fk.sleep, now=lambda: 0.0, pace_s=0, rate_wait_s=30, log=lambda *a: None)
    r = j.rate_one("m", SYS, items(1)[0])
    assert r["features"] is not None and r["attempts"] == 1 and len(fk.calls) == 3
    assert fk.sleeps == [42.0, 42.0], fk.sleeps  # waits honour retryDelay
    # rate limit does not use up parse retries; persistent 429 gives up
    fk = Fake(lambda n, m, b: (429, "slow down"))
    j = J.Judge(FAKE_KEY, post=fk.post, sleep=fk.sleep, now=lambda: 0.0, pace_s=0, max_rate_retries=2, log=lambda *a: None)
    st, _ = j.call("m", {})
    assert st == 429 and len(fk.calls) == 3
    # pacing: consecutive calls at least pace_s apart
    t = [0.0]
    fk = Fake(always_good)
    j = J.Judge(FAKE_KEY, post=fk.post, sleep=lambda s: (fk.sleeps.append(s), t.__setitem__(0, t[0] + s)),
                now=lambda: t[0], pace_s=6.5, log=lambda *a: None)
    j.rate_one("m", SYS, items(1)[0])
    j.rate_one("m", SYS, items(1)[0])
    assert fk.sleeps == [6.5], fk.sleeps


@test
def model_fallback():
    def script_404(n, model, body):
        return (404, '{"error":{"message":"model not found"}}') if model == "gemini-2.5-flash" else (200, resp(GOOD_TXT))
    fk = Fake(script_404)
    res = J.run(items(1), SYS, FAKE_KEY, MemStore(), post=fk.post, sleep=fk.sleep, now=lambda: 0.0, pace_s=0, log=lambda *a: None)
    assert res["model"] == "gemini-3.8-flash" and "not callable" in res["model_reason"] and "404" in res["model_reason"]
    assert [c[3] for c in fk.calls] == ["gemini-2.5-flash", "gemini-3.8-flash", "gemini-3.8-flash"]
    # permission error
    fk = Fake(lambda n, m, b: (403, "perm") if m == "gemini-2.5-flash" else (200, resp(GOOD_TXT)))
    assert J.run(items(1), SYS, FAKE_KEY, MemStore(), post=fk.post, sleep=fk.sleep, now=lambda: 0.0, pace_s=0, log=lambda *a: None)["model"] == "gemini-3.8-flash"
    # primary fine -> no fallback call
    fk = Fake(always_good)
    res = J.run(items(1), SYS, FAKE_KEY, MemStore(), post=fk.post, sleep=fk.sleep, now=lambda: 0.0, pace_s=0, log=lambda *a: None)
    assert res["model"] == "gemini-2.5-flash" and all(c[3] == "gemini-2.5-flash" for c in fk.calls)
    # both fail -> loud
    fk = Fake(lambda n, m, b: (404, "nope"))
    try:
        J.run(items(1), SYS, FAKE_KEY, MemStore(), post=fk.post, sleep=fk.sleep, now=lambda: 0.0, pace_s=0, log=lambda *a: None)
    except RuntimeError as e:
        assert "no model callable" in str(e)
    else:
        raise AssertionError
    # a persistent rate limit on the test call is NOT taken as "model not callable"
    fk = Fake(lambda n, m, b: (429, "quota"))
    try:
        J.run(items(1), SYS, FAKE_KEY, MemStore(), post=fk.post, sleep=fk.sleep, now=lambda: 0.0, pace_s=0, max_rate_retries=1, log=lambda *a: None)
    except RuntimeError as e:
        assert "not a model-availability error" in str(e)
        assert all(c[3] == "gemini-2.5-flash" for c in fk.calls)
    else:
        raise AssertionError


@test
def resume():
    class Boom(Exception):
        pass
    its = items(5)
    store = MemStore()
    count = {"n": 0}

    def script(n, model, body):
        # call 1 = model test; texts are calls 2..; die on the 4th text's call
        count["n"] += 1
        if count["n"] == 5:
            raise Boom()
        return 200, resp(GOOD_TXT)
    fk = Fake(script)
    try:
        J.run(its, SYS, FAKE_KEY, store, post=fk.post, sleep=fk.sleep, now=lambda: 0.0, pace_s=0, log=lambda *a: None)
    except Boom:
        pass
    else:
        raise AssertionError
    assert sorted(store.state["done"]) == ["t0", "t1", "t2"] and store.state["model"] == "gemini-2.5-flash"
    first_usage = store.state["usage"]["totalTokenCount"]
    fk2 = Fake(always_good)
    res = J.run(its, SYS, FAKE_KEY, store, post=fk2.post, sleep=fk2.sleep, now=lambda: 0.0, pace_s=0, log=lambda *a: None)
    assert len(fk2.calls) == 2 and [json.loads(json.dumps(c[2]))["contents"][0]["parts"][0]["text"][-13:] for c in fk2.calls] == ["text number 3", "text number 4"]
    assert res["n_resumed_from_state"] == 3 and res["n_valid"] == 5 and [r["id"] for r in res["results"]] == [i["id"] for i in its]
    assert store.state["usage"]["totalTokenCount"] == first_usage + 34  # cumulative across invocations
    # fully done -> zero calls
    fk3 = Fake(always_good)
    res = J.run(its, SYS, FAKE_KEY, store, post=fk3.post, sleep=fk3.sleep, now=lambda: 0.0, pace_s=0, log=lambda *a: None)
    assert fk3.calls == [] and res["n_valid"] == 5
    # DirStore round trip
    with tempfile.TemporaryDirectory() as d:
        ds = J.DirStore(d, "abc")
        assert ds.load() is None
        ds.save({"model": "m", "done": {}})
        assert J.DirStore(d, "abc").load()["model"] == "m"
    # duplicate ids refused
    try:
        J.run([its[0], its[0]], SYS, FAKE_KEY, MemStore(), post=fk3.post, sleep=fk3.sleep, log=lambda *a: None)
    except ValueError:
        pass
    else:
        raise AssertionError


@test
def launcher_files():
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        (d / "TAB_appendixD_prompt.txt").write_text("TAB PROMPT\nline2\n", encoding="utf-8")
        (d / "JUDGE_INSTRUCTIONS_v1.md").write_text(
            "# T\n\n## Rules\n1. blind\n\n## Conventions that the rubric does not cover (ours)\n- **A.** a\n- **B.** b\n\n"
            "## Output\nWrite json\n", encoding="utf-8")
        rows = [{"id": "x1", "prompt": "p1", "text": "t1", "arm": "SECRET"}, {"id": "x2", "prompt": "p2", "text": "t2"}]
        (d / "texts_blind.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
        items_, system_text, run_id = L.load_inputs(d)
        assert items_ == [{"id": "x1", "prompt": "p1", "text": "t1"}, {"id": "x2", "prompt": "p2", "text": "t2"}]  # extra field dropped
        assert system_text == ("TAB PROMPT\nline2\n\n## Conventions that the rubric does not cover (ours)\n- **A.** a\n- **B.** b\n")
        assert "Rules" not in system_text and "Output" not in system_text and len(run_id) == 12
        assert L.load_inputs(d)[2] == run_id
        fk = Fake(lambda n, m, b: (200, resp(GOOD_TXT)) if "t1" in b["contents"][0]["parts"][0]["text"] else (200, resp("garbage")))
        res = J.run(items_, system_text, FAKE_KEY, MemStore(), post=fk.post, sleep=fk.sleep, now=lambda: 0.0, pace_s=0, log=lambda *a: None)
        meta = L.write_outputs(res, d, {"run_id": run_id})
        ratings = json.loads((d / "ratings_gemini.json").read_text())
        assert [r["id"] for r in ratings] == ["x1"] and list(ratings[0]["features"]) == L.KEYS
        raw = [json.loads(l) for l in (d / "gemini_raw.jsonl").read_text().splitlines()]
        assert [r["id"] for r in raw] == ["x1", "x2"] and raw[1]["attempts"] == 3 and raw[1]["raw"] == "garbage"
        m = json.loads((d / "gemini_meta.json").read_text())
        assert m["model"] == "gemini-2.5-flash" and m["n_valid"] == 1 and m["n_invalid"] == 1 and m["share_valid"] == 0.5
        assert m["invalid_ids"] == ["x2"] and m["usage_total"]["totalTokenCount"] > 0
        # refuses a second write
        try:
            L.write_outputs(res, d, {})
        except SystemExit as e:
            assert "refusing" in str(e)
        else:
            raise AssertionError
        # refuses to start when output exists
        try:
            L.refuse_if_outputs_exist('primary', d)
        except SystemExit:
            pass
        else:
            raise AssertionError
        # the real instructions file yields the right block
        real = Path(L.JUDGE_DIR / "JUDGE_INSTRUCTIONS_v1.md")
        if real.exists():
            blk = L.conventions_block(real.read_text(encoding="utf-8"))
            assert blk.startswith("## Conventions that the rubric does not cover") and "**Doubt.**" in blk and "## Output" not in blk and "Rules" not in blk


@test
def key_lookup_names_only():
    assert J.SECRET_NAME == "gemini-dec2026-solog"
    assert J.find_key({"GEMINI_API_KEY": "v1", "GOOGLE_API_KEY": "v2"}) == ("GEMINI_API_KEY", "v1")
    assert J.find_key({"GOOGLE_API_KEY": "v2", "API_KEY": "v3"})[0] == "GOOGLE_API_KEY"
    assert J.find_key({"GEMINI_KEY": "a", "GOOGLE_GENAI_API_KEY": "b"})[0] == "GEMINI_KEY"
    assert J.find_key({"GOOGLE_GENAI_API_KEY": "b"})[0] == "GOOGLE_GENAI_API_KEY"
    assert J.find_key({"API_KEY": "z", "PATH": "x"})[0] == "API_KEY"
    # fallback: name contains GEMINI/GENAI/GOOGLE and KEY
    assert J.find_key({"PATH": "x", "MY_GEMINI_SECRET_KEY": "q", "HOME": "h"})[0] == "MY_GEMINI_SECRET_KEY"
    assert J.find_key({"GENAI_TOKEN_KEY": "q"})[0] == "GENAI_TOKEN_KEY"
    # empty value is skipped; nothing found -> error that lists names only
    try:
        J.find_key({"GEMINI_API_KEY": "", "PATH": "/bin", "SECRETVALUE": "sekrit"})
    except RuntimeError as e:
        assert "sekrit" not in str(e) and "no API key variable" in str(e)
    else:
        raise AssertionError


@test
def temperature_fallback():
    def script(n, model, body):
        if model == "gemini-4-hydrogen" and "temperature" in body["generationConfig"]:
            return 400, json.dumps({"error": {"message": "Unsupported value: temperature does not support 0 with this model"}})
        return 200, resp(GOOD_TXT)
    fk = Fake(script)
    store = MemStore()
    res = J.run(items(2), SYS, FAKE_KEY, store, post=fk.post, sleep=fk.sleep, now=lambda: 0.0, pace_s=0, log=lambda *a: None,
                models=J.MODEL_ORDER["strong"], max_output_tokens=J.MAX_TOKENS["strong"])
    assert res["model"] == "gemini-4-hydrogen" and res["n_valid"] == 2
    assert res["temperature_dropped"] == ["gemini-4-hydrogen"] and "rejected temperature" in res["model_reason"]
    # first call tried with temperature, every later call went without it, no repeated 400
    assert "temperature" in fk.calls[0][2]["generationConfig"]
    assert all("temperature" not in c[2]["generationConfig"] for c in fk.calls[1:])
    assert sum(1 for c in fk.calls if "temperature" in c[2]["generationConfig"]) == 1
    assert fk.calls[-1][2]["generationConfig"]["maxOutputTokens"] == 32768
    assert store.state["no_temp"] == ["gemini-4-hydrogen"]
    # resume remembers it
    fk2 = Fake(script)
    J.run(items(3), SYS, FAKE_KEY, store, post=fk2.post, sleep=fk2.sleep, now=lambda: 0.0, pace_s=0, log=lambda *a: None,
          models=J.MODEL_ORDER["strong"])
    assert len(fk2.calls) == 1 and "temperature" not in fk2.calls[0][2]["generationConfig"]
    # a 400 that does not name temperature is not treated as a temperature problem
    fk3 = Fake(lambda n, m, b: (400, "bad request: something else"))
    j = J.Judge(FAKE_KEY, post=fk3.post, sleep=fk3.sleep, now=lambda: 0.0, pace_s=0, log=lambda *a: None)
    assert j.call("m", J.build_request("s", "u"))[0] == 400 and len(fk3.calls) == 1 and not j.no_temp


@test
def strong_model_order():
    fk = Fake(lambda n, m, b: (404, "no") if m == "gemini-4-hydrogen" else (200, resp(GOOD_TXT)))
    res = J.run(items(1), SYS, FAKE_KEY, MemStore(), post=fk.post, sleep=fk.sleep, now=lambda: 0.0, pace_s=0, log=lambda *a: None,
                models=J.MODEL_ORDER["strong"])
    assert res["model"] == "gemini-4-neon" and "gemini-4-hydrogen" in res["model_reason"]
    assert J.MODEL_ORDER["primary"] == ["gemini-2.5-flash", "gemini-3.8-flash"]


@test
def probe_function():
    def script(n, model, body):
        if model == "gemini-3.8-flash":
            return 404, json.dumps({"error": {"message": "models/gemini-3.8-flash is not found FAKEKEY-abc123-NOT-REAL"}})
        if model == "gemini-4-hydrogen" and "temperature" in body["generationConfig"]:
            return 400, "temperature unsupported"
        return 200, resp("ok")
    fk = Fake(script)
    j = J.Judge(FAKE_KEY, post=fk.post, sleep=fk.sleep, now=lambda: 0.0, pace_s=0, log=lambda *a: None)
    out = {r["model"]: r for r in j.probe(J.PROBE_MODELS)}
    assert list(out) == ["gemini-2.5-flash", "gemini-3.8-flash", "gemini-4-argon", "gemini-3.1-pro-preview",
                         "gemini-4-hydrogen", "gemini-4-neon"]
    assert out["gemini-2.5-flash"]["callable"] and out["gemini-2.5-flash"]["temperature_0_accepted"] is True
    assert out["gemini-2.5-flash"]["usage"]["totalTokenCount"] == 17 and out["gemini-2.5-flash"]["output"] == "ok"
    assert not out["gemini-3.8-flash"]["callable"] and out["gemini-3.8-flash"]["status"] == 404
    assert "not found" in out["gemini-3.8-flash"]["message"] and FAKE_KEY not in json.dumps(out)
    assert out["gemini-4-hydrogen"]["callable"] and out["gemini-4-hydrogen"]["temperature_0_accepted"] is False
    assert out["gemini-4-argon"]["callable"] and out["gemini-4-neon"]["temperature_0_accepted"] is True
    assert FAKE_KEY not in json.dumps(out)


PMD = """# Records for blind classification (Run 49)

Each section is one patient.

## Patient P1

### Scores

- Naming: 0.50

### Connected text

Prompt: hello

> Reply one

## Patient P2

### Scores

text two
## Patient P10
x
"""


def good_patient(code="P1", **kw):
    d = {"patient": code, "label": "anomic", "reason": "Fluent text, naming fails.", "fluency": "fluent",
         "comprehension": "good", "repetition": "good", "naming": "poor"}
    d.update(kw)
    return d


@test
def patient_splitter_and_validation():
    parts = J.split_patients(PMD)
    assert [p["id"] for p in parts] == ["P1", "P2", "P10"]
    assert parts[0]["record"].startswith("## Patient P1\n") and "Reply one" in parts[0]["record"]
    assert "Reply one" not in parts[1]["record"] and "Records for blind" not in parts[0]["record"]
    assert J.split_patients("nothing here") == []
    assert [p["id"] for p in J.split_patients("# Case Q3\nx\n# Case Q4\ny", r"^# Case (Q\d+)$")] == ["Q3", "Q4"]
    try:
        J.split_patients("## Patient P1\na\n## Patient P1\nb")
    except ValueError:
        pass
    else:
        raise AssertionError
    assert len(J.PATIENT_LABELS) == 10
    ok = J.parse_patient("```json\n" + json.dumps(good_patient()) + "\n```", "P1")
    assert list(ok) == J.PATIENT_KEYS and ok["label"] == "anomic"
    for lab in J.PATIENT_LABELS:
        assert J.parse_patient(json.dumps(good_patient(label=lab)), "P1")["label"] == lab
    for bad, why in [(good_patient(label="Anomic"), "ten labels"), (good_patient(label="Wernicke\u2019s"), "ten labels"),
                     (good_patient(label="anomic aphasia"), "ten labels"), (good_patient("P2"), "expected 'P1'"),
                     (good_patient(fluency="mixed"), "fluency"), (good_patient(naming="ok"), "naming"),
                     (good_patient(reason=""), "reason")]:
        try:
            J.parse_patient(json.dumps(bad), "P1")
        except J.ParseError as e:
            assert why in str(e), (bad, str(e))
        else:
            raise AssertionError(bad)
    d = good_patient()
    d.pop("repetition")
    for raw, why in [(json.dumps(d), "missing keys: repetition"), ("nope", "no JSON"), ("", "empty")]:
        try:
            J.parse_patient(raw, "P1")
        except J.ParseError as e:
            assert why in str(e)
        else:
            raise AssertionError


@test
def patient_run_and_launcher_judges():
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        (d / "patients_blind.md").write_text(PMD, encoding="utf-8")
        (d / "PATIENT_INSTRUCTIONS_v1.md").write_text("PATIENT INSTRUCTIONS FULL TEXT\n## Labels\n- x\n", encoding="utf-8")
        (d / "TAB_appendixD_prompt.txt").write_text("TAB\n", encoding="utf-8")
        (d / "JUDGE_INSTRUCTIONS_v1.md").write_text("## Conventions that the rubric does not cover\n- a\n## Output\nx\n", encoding="utf-8")
        (d / "texts_blind.jsonl").write_text(json.dumps({"id": "a", "prompt": "p", "text": "t"}) + "\n", encoding="utf-8")
        items_, system_text, run_id = L.load_patient_inputs(d)
        assert [i["id"] for i in items_] == ["P1", "P2", "P10"] and system_text.startswith("PATIENT INSTRUCTIONS FULL TEXT")
        assert system_text == (d / "PATIENT_INSTRUCTIONS_v1.md").read_text(encoding="utf-8")  # full text, unchanged

        def script(n, model, body):
            u = body["contents"][0]["parts"][0]["text"]
            if "Patient P2" in u:
                return 200, resp(json.dumps(good_patient("P2", label="Broca's", fluency="non-fluent")))
            if "Patient P10" in u:
                return 200, resp("I refuse")
            return 200, resp(json.dumps(good_patient("P1")))
        fk = Fake(script)
        res = J.run(items_, system_text, FAKE_KEY, MemStore(), post=fk.post, sleep=fk.sleep, now=lambda: 0.0, pace_s=0,
                    log=lambda *a: None, models=J.MODEL_ORDER["strong"], max_output_tokens=J.MAX_TOKENS["strong"], kind="patient")
        assert res["model"] == "gemini-4-hydrogen" and res["n_valid"] == 2 and res["n_invalid"] == 1
        sent = [c for c in fk.calls if c[2]["systemInstruction"]["parts"][0]["text"] == system_text]
        assert len(sent) == 5  # P1 once, P2 once, P10 three attempts (the tiny test call has its own system text)
        p1 = [c for c in sent if c[2]["contents"][0]["parts"][0]["text"] == items_[0]["record"]]
        assert len(p1) == 1  # the user content is exactly that patient's record
        p10 = [r for r in res["results"] if r["id"] == "P10"][0]
        assert p10["attempts"] == 3 and p10["features"] is None
        meta = L.write_outputs(res, d, {"run_id": run_id}, "patients")
        pj = json.loads((d / "patients_gemini_strong.json").read_text())
        assert [p["patient"] for p in pj] == ["P1", "P2"] and pj[1]["label"] == "Broca's"
        assert (d / "patients_gemini_strong_raw.jsonl").exists() and meta["n_invalid"] == 1 and meta["invalid_ids"] == ["P10"]
        # patients outputs exist -> patients refuses, primary and strong do not
        try:
            L.refuse_if_outputs_exist("patients", d)
        except SystemExit:
            pass
        else:
            raise AssertionError
        L.refuse_if_outputs_exist("primary", d)
        L.refuse_if_outputs_exist("strong", d)
        # strong text judge writes its own three files, primary's stay absent
        fk2 = Fake(always_good)
        r2 = J.run([{"id": "a", "prompt": "p", "text": "t"}], system_text, FAKE_KEY, MemStore(), post=fk2.post, sleep=fk2.sleep,
                   now=lambda: 0.0, pace_s=0, log=lambda *a: None, models=J.MODEL_ORDER["strong"])
        L.write_outputs(r2, d, {}, "strong")
        for n in ("ratings_gemini_strong.json", "gemini_strong_raw.jsonl", "gemini_strong_meta.json"):
            assert (d / n).exists()
        assert not (d / "ratings_gemini.json").exists()
        assert json.loads((d / "gemini_strong_meta.json").read_text())["model"] == "gemini-4-hydrogen"
        try:
            L.write_outputs(r2, d, {}, "strong")
        except SystemExit:
            pass
        else:
            raise AssertionError
        # run ids differ between judges on the same texts
        assert L.inputs_for("primary", d)[2] != L.inputs_for("strong", d)[2]
        assert L.main.__name__ == "main" and set(L.JUDGES) == {"primary", "strong", "patients"}


if __name__ == "__main__":
    bad = 0
    for t in TESTS:
        try:
            t()
            print("PASS", t.__name__)
        except Exception:
            bad += 1
            print("FAIL", t.__name__)
            traceback.print_exc()
    print("%d/%d passed" % (len(TESTS) - bad, len(TESTS)))
    sys.exit(1 if bad else 0)
