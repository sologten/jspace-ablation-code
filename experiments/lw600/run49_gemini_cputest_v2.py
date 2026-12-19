"""Offline test of run49_gemini_judge_v2.py and the launcher helpers. Fake HTTP, fake clock, no network, no modal.
Run:  /usr/bin/python3 experiments/lw600/run49_gemini_cputest_v2.py"""
import importlib.util
import json
import sys
import tempfile
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent


def load(name, fname):
    spec = importlib.util.spec_from_file_location(name, HERE / fname)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


J = load("r49g2", "run49_gemini_judge_v2.py")
L = load("r49l2", "run49_gemini_launch_v2.py")
J1 = load("r49g1", "run49_gemini_judge.py")

KEY = "FAKEKEY-abc123-NOT-REAL"
GOOD = {n: 0 for n in J.TAB_NAME_TO_KEY}
GOOD["Anomia"] = 1
GOOD_TXT = json.dumps(GOOD, ensure_ascii=False)
SYS = "SYS"


def resp(text):
    return json.dumps({"candidates": [{"content": {"parts": [{"text": text}]}, "finishReason": "STOP"}],
                       "usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 5, "thoughtsTokenCount": 2,
                                         "totalTokenCount": 17}})


class Clock:
    def __init__(self):
        self.t = 0.0
        self.sleeps = []

    def now(self):
        return self.t

    def sleep(self, s):
        self.sleeps.append(s)
        self.t += s


class Fake:
    """script(call_no, body) -> (status, text, retry_after)."""

    def __init__(self, script, clock):
        self.script, self.clock, self.calls = script, clock, []

    def post(self, url, headers, body, timeout=120):
        self.calls.append((url, dict(headers), body))
        r = self.script(len(self.calls), body)
        return r if len(r) == 3 else (r[0], r[1], None)


class Mem:
    def __init__(self, state=None):
        self.state, self.saves = state, 0

    def load(self):
        return json.loads(json.dumps(self.state)) if self.state else None

    def save(self, s):
        self.state = json.loads(json.dumps(s))
        self.saves += 1


def items(n):
    return [{"id": "t%d" % i, "prompt": "P%d" % i, "text": "text %d" % i} for i in range(n)]


def good(n, body):
    return 200, resp(GOOD_TXT)


def run(its, script, store=None, old=None, wall=10 ** 9, clock=None, kind="features", pace=0.0, rng=lambda: 0.0, **kw):
    clock = clock or Clock()
    fk = Fake(script, clock)
    store = store or Mem()
    res = J.run_job(its, SYS, KEY, store, old, kind=kind, wall_s=wall, pace_s=pace, post=fk.post, sleep=clock.sleep,
                    now=clock.now, rng=rng, log=lambda *a: None, name="x", **kw)
    return res, store, fk, clock


def old_state(model="m1", valid=("t0",), invalid=("t1",)):
    done = {}
    for i in valid:
        done[i] = {"id": i, "features": {k: 0 for k in J.KEYS}, "raw": GOOD_TXT, "attempts": 1, "error": None}
    for i in invalid:
        done[i] = {"id": i, "features": None, "raw": "HTTP 503: overloaded", "attempts": 3, "error": "http 503"}
    return {"model": model, "model_reason": "r", "done": done, "usage": {"totalTokenCount": 100}, "no_temp": ["m1"]}


TESTS = []


def test(f):
    TESTS.append(f)
    return f


@test
def same_parsers_as_v1():
    assert J.KEYS == J1.KEYS and J.PATIENT_LABELS == J1.PATIENT_LABELS and J.TAB_NAME_TO_KEY == J1.TAB_NAME_TO_KEY
    assert J.parse_features(GOOD_TXT) == J1.parse_features(GOOD_TXT)
    assert J.APP_NAME == "lw600-r49g2" and J.STATE_PREFIX == "r49g2_" and J.OLD_PREFIX == "r49g_"
    assert J.JOB_ORDER == ["patients", "strong", "primary"] and J.WALL_S == {"patients": 3600.0, "strong": 18000.0, "primary": 18000.0}


@test
def transport_failures_never_stored():
    # 7 transport failures of every kind, then a good answer: one rating, valid, attempts 1, nothing invalid
    seq = [(503, "overloaded"), (429, "quota"), (500, "x"), (502, "x"), (504, "x"), (0, "TimeoutError: t"), (408, "t")]
    st = Mem(old_state(valid=(), invalid=()))

    def script(n, body):
        return seq[n - 1] if n <= len(seq) else good(n, body)
    res, st, fk, ck = run(items(1), script, store=st)
    assert res["status"] == "complete" and res["n_valid"] == 1 and res["n_invalid"] == 0
    assert st.state["done"]["t0"]["attempts"] == 1 and len(fk.calls) == 8
    assert res["transport_this_invocation"] == {"503": 1, "429": 1, "500": 1, "502": 1, "504": 1, "0": 1, "408": 1}
    # permanent 429: nothing is ever stored, job ends at the deadline with the text pending
    res, st, fk, ck = run(items(2), lambda n, b: (429, "RESOURCE_EXHAUSTED quota"), store=Mem(old_state(valid=(), invalid=())), wall=3600)
    assert res["status"] == "deadline" and res["n_valid"] == 0 and res["n_invalid"] == 0 and res["n_pending"] == 2
    assert st.state["done"] == {} and ck.t <= 3600 + 1e-6 and ck.t >= 3600 - 1e-6
    assert res["last_transport"]["status"] == 429 and "quota" in res["last_transport"]["message"]
    assert st.state["status"] == "deadline" and st.state["transport_counts"]["429"] > 3


@test
def backoff_rules():
    j = J.Judge2(KEY, rng=lambda: 0.0, log=lambda *a: None)
    assert j.wait_for(1, 429, "", None) == 60.0           # 429 never under 60 s
    assert j.wait_for(1, 503, "", None) == 15.0
    assert j.wait_for(2, 503, "", None) == 30.0 and j.wait_for(3, 503, "", None) == 60.0
    assert j.wait_for(1, 429, "", 200.0) == 200.0          # Retry-After honoured
    assert j.wait_for(1, 429, '{"retryDelay": "75s"}', None) == 76.0
    assert j.wait_for(20, 503, "", None) == 900.0          # cap 15 minutes
    assert j.wait_for(1, 429, "", 5000.0) == 900.0         # cap also on Retry-After
    j2 = J.Judge2(KEY, rng=lambda: 1.0, log=lambda *a: None)
    assert 60.0 <= j2.wait_for(1, 429, "", None) <= 75.0 and j2.wait_for(20, 503, "", None) == 900.0
    # the waits actually slept follow the rules, including Retry-After from the header
    seq = [(429, "q", 123.0), (429, "q", None), (503, "o", None)]
    res, st, fk, ck = run(items(1), lambda n, b: seq[n - 1] if n <= 3 else good(n, b), store=Mem(old_state(valid=(), invalid=())))
    assert ck.sleeps[0] == 123.0 and ck.sleeps[1] == 60.0 and ck.sleeps[2] == 60.0  # k=3 for a 503: 15*4 = 60


@test
def parse_failures_retried_twice_then_invalid():
    res, st, fk, ck = run(items(1), lambda n, b: (200, resp("I cannot")), store=Mem(old_state(valid=(), invalid=())))
    assert res["n_invalid"] == 1 and st.state["done"]["t0"]["attempts"] == 3 and len(fk.calls) == 3
    assert st.state["done"]["t0"]["features"] is None and "no JSON" in st.state["done"]["t0"]["error"]
    assert res["status"] == "complete"
    # transport failures inside do not consume parse attempts
    seq = [(200, resp("bad")), (503, "x"), (200, resp("bad")), (429, "q"), (200, resp(GOOD_TXT))]
    res, st, fk, ck = run(items(1), lambda n, b: seq[n - 1], store=Mem(old_state(valid=(), invalid=())))
    assert res["n_valid"] == 1 and st.state["done"]["t0"]["attempts"] == 3


@test
def seeding_valid_only():
    its = items(4)
    old = Mem(old_state(valid=("t0", "t2"), invalid=("t1",)))
    old.state["done"]["t3"] = {"id": "t3", "features": {k: 0 for k in J.KEYS}, "raw": "not json", "attempts": 1, "error": None}  # fails re-parse
    res, st, fk, ck = run(its, good, store=Mem(), old=old)
    seeded = st.state["seeded"]
    assert seeded == {"n_old_done": 4, "n_valid_kept": 2, "n_old_not_kept": 2}, seeded
    assert len(fk.calls) == 2 and res["n_valid"] == 4 and res["n_resumed_from_state"] == 2
    assert st.state["model"] == "m1" and st.state["usage"]["totalTokenCount"] == 100 + 34 and st.state["no_temp"] == ["m1"]
    # the old store object is untouched
    assert old.saves == 0 and old.state["done"]["t1"]["features"] is None
    # no model in old state -> abort, nothing rated
    res, st, fk, ck = run(items(1), good, store=Mem(), old=Mem({"done": {}}))
    assert res["status"] == "aborted" and fk.calls == []


@test
def resume_and_deadline_clean_exit():
    its = items(5)
    st = Mem(old_state(valid=(), invalid=()))
    # call 1..2 good, then permanent 503 -> deadline, 2 saved
    res, st, fk, ck = run(its, lambda n, b: good(n, b) if n <= 2 else (503, "x"), store=st, wall=600)
    assert res["status"] == "deadline" and res["n_valid"] == 2 and res["n_pending"] == 3 and st.state["status"] == "deadline"
    assert sorted(st.state["done"]) == ["t0", "t1"]
    # second invocation completes the rest and only calls for the rest
    res, st, fk, ck = run(its, good, store=st)
    assert res["status"] == "complete" and res["n_valid"] == 5 and len(fk.calls) == 3 and res["n_resumed_from_state"] == 2
    assert st.state["usage"]["totalTokenCount"] == 100 + 17 * 5, st.state["usage"]
    # already complete -> zero calls
    res, st, fk, ck = run(its, good, store=st)
    assert fk.calls == [] and res["status"] == "complete"


@test
def fatal_errors_abort_without_storing():
    for status, body in [(403, "PERMISSION_DENIED"), (401, "x"), (404, "model not found"), (400, "API key not valid. Please pass a valid API key.")]:
        res, st, fk, ck = run(items(2), lambda n, b, s=status, t=body: (s, t), store=Mem(old_state(valid=(), invalid=())))
        assert res["status"] == "aborted" and st.state["done"] == {} and len(fk.calls) == 1 and str(status) in res["abort"]
    # another 400 about one request: three attempts, then invalid
    res, st, fk, ck = run(items(1), lambda n, b: (400, "bad request"), store=Mem(old_state(valid=(), invalid=())))
    assert res["status"] == "complete" and res["n_invalid"] == 1 and len(fk.calls) == 3


@test
def temperature_fallback():
    def script(n, b):
        if "temperature" in b["generationConfig"]:
            return 400, '{"error":{"message":"temperature not supported"}}'
        return good(n, b)
    res, st, fk, ck = run(items(2), script, store=Mem(old_state(valid=(), invalid=()) | {"no_temp": []}))
    assert res["n_valid"] == 2 and st.state["no_temp"] == ["m1"]
    assert sum(1 for c in fk.calls if "temperature" in c[2]["generationConfig"]) == 1
    # remembered from the old state: no 400 at all
    res, st, fk, ck = run(items(1), script, store=Mem(old_state(valid=(), invalid=())))
    assert len(fk.calls) == 1 and "temperature" not in fk.calls[0][2]["generationConfig"]


@test
def secrecy_and_request_format():
    res, st, fk, ck = run(items(1), lambda n, b: (503, "overloaded " + KEY) if n == 1 else good(n, b), store=Mem(old_state(valid=(), invalid=())))
    url, headers, body = fk.calls[-1]
    assert url == "https://generativelanguage.googleapis.com/v1beta/models/m1:generateContent" and KEY not in url
    assert headers["x-goog-api-key"] == KEY
    assert body["contents"][0]["parts"][0]["text"] == "Prompt given to the writer:\nP0\n\nText to rate:\ntext 0"
    assert KEY not in json.dumps(res) and KEY not in json.dumps(st.state) and "[REDACTED]" in st.state["last_transport"]["message"]
    logs = []
    J.run_job(items(1), SYS, KEY, Mem(old_state(valid=(), invalid=())), None, post=Fake(lambda n, b: (503, "boom " + KEY) if n == 1 else good(n, b), Clock()).post,
              sleep=lambda s: None, now=Clock().now, log=logs.append, name="x", pace_s=0)
    assert KEY not in "\n".join(logs)


@test
def pacing():
    ck = Clock()
    res, st, fk, ck = run(items(3), good, store=Mem(old_state(valid=(), invalid=())), clock=ck, pace=2.0)
    assert ck.sleeps == [2.0, 2.0] and ck.t == 4.0


@test
def patients_kind_and_run_all_order():
    pr = {"patient": "P1", "label": "anomic", "reason": "r", "fluency": "fluent", "comprehension": "good", "repetition": "good", "naming": "poor"}
    pits = [{"id": "P1", "record": "## Patient P1\nx\n"}]
    res, st, fk, ck = run(pits, lambda n, b: (200, resp(json.dumps(pr))), store=Mem(old_state(valid=(), invalid=())), kind="patient")
    assert res["n_valid"] == 1 and st.state["done"]["P1"]["features"]["label"] == "anomic"
    # run_all: order of jobs as given, each with its own state file, old state seeded from the old prefix
    with tempfile.TemporaryDirectory() as d:
        for rid in ("aa", "bb", "cc"):
            json.dump(old_state(valid=("t0",), invalid=("t1",)), open("%s/r49g_%s.json" % (d, rid), "w"))
        jobs = [{"name": nm, "kind": "features", "run_id": rid, "items": items(2), "system_text": SYS,
                 "max_output_tokens": 100, "wall_s": 1000.0} for nm, rid in (("patients", "aa"), ("strong", "bb"), ("primary", "cc"))]
        order = []
        ck = Clock()

        def script(n, b):
            order.append(1)
            return good(n, b)
        fk = Fake(script, ck)
        out = J.run_all(jobs, KEY, d, post=fk.post, sleep=ck.sleep, now=ck.now, rng=lambda: 0.0, log=lambda *a: None, pace_s=0)
        assert [o["name"] for o in out] == ["patients", "strong", "primary"] and all(o["status"] == "complete" for o in out)
        assert len(fk.calls) == 3  # one text per job (t1); t0 seeded
        for rid in ("aa", "bb", "cc"):
            s = json.load(open("%s/r49g2_%s.json" % (d, rid)))
            assert s["seeded"]["n_valid_kept"] == 1 and len(s["done"]) == 2
            assert json.load(open("%s/r49g_%s.json" % (d, rid)))["done"]["t1"]["features"] is None  # old file untouched


@test
def launcher_jobs_and_outputs():
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        (d / "TAB_appendixD_prompt.txt").write_text("TAB\n", encoding="utf-8")
        (d / "JUDGE_INSTRUCTIONS_v1.md").write_text("## Conventions that the rubric does not cover\n- a\n## Output\nx\n", encoding="utf-8")
        (d / "texts_blind.jsonl").write_text("\n".join(json.dumps({"id": "x%d" % i, "prompt": "p", "text": "t", "arm": "S"}) for i in range(2)) + "\n", encoding="utf-8")
        (d / "patients_blind.md").write_text("## Patient P1\na\n## Patient P2\nb\n", encoding="utf-8")
        (d / "PATIENT_INSTRUCTIONS_v1.md").write_text("PI\n", encoding="utf-8")
        jobs = L.build_jobs(["patients", "strong", "primary"], d)
        assert [j["name"] for j in jobs] == ["patients", "strong", "primary"]
        assert [j["wall_s"] for j in jobs] == [3600.0, 18000.0, 18000.0]
        assert [j["max_output_tokens"] for j in jobs] == [32768, 32768, 8192] and [j["kind"] for j in jobs] == ["patient", "features", "features"]
        assert len({j["run_id"] for j in jobs}) == 3 and all("arm" not in i for i in jobs[1]["items"])
        # outputs from a complete state through the v1 writer (same file names the analyzer expects)
        its = jobs[2]["items"]
        res, st, fk, ck = run(its, lambda n, b: good(n, b) if n < 2 else (200, resp("junk")), store=Mem(old_state(valid=(), invalid=())), max_output_tokens=10)
        results = [st.state["done"][i["id"]] for i in its]
        c = J.count_state(st.state, its)
        assert c == {"n_texts": 2, "n_valid": 1, "n_invalid": 1, "n_pending": 0}, c
        meta = L.L1.write_outputs({"model": "m1", "model_reason": "r", "n_texts": 2, "n_valid": 1, "n_invalid": 1, "results": results}, d, {}, "primary")
        assert meta["n_invalid"] == 1 and (d / "ratings_gemini.json").exists() and (d / "gemini_raw.jsonl").exists()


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
