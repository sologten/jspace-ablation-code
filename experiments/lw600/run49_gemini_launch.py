"""Run 49: launcher for the Gemini judges (run on the device, in the venv that has modal).

Preamble:  . $HOME/mvenv/bin/activate && export MODAL_CONFIG_PATH=$HOME/mnt/preference-workspace/modal.toml && cd $HOME/mnt/preference-workspace
  modal deploy experiments/lw600/run49_gemini_judge.py          (app lw600-r49g; secret gemini-dec2026-solog)
  python3 experiments/lw600/run49_gemini_launch.py start  primary|strong|patients [--pace 1.0]
  python3 experiments/lw600/run49_gemini_launch.py fetch  primary|strong|patients [--wait 150]

primary:  texts_blind.jsonl -> ratings_gemini.json, gemini_raw.jsonl, gemini_meta.json                (gemini-2.5-flash, else gemini-3.8-flash)
strong:   texts_blind.jsonl -> ratings_gemini_strong.json, gemini_strong_raw.jsonl, gemini_strong_meta.json  (gemini-4-hydrogen, else gemini-4-neon)
patients: patients_blind.md -> patients_gemini_strong.json, patients_gemini_strong_raw.jsonl, patients_gemini_strong_meta.json (strong model order)
Each judge refuses to start or fetch if its own outputs exist. If a call dies (timeout), run `start` again: the same
inputs give the same run_id, so the function continues from its saved progress.
"""
import argparse
import hashlib
import importlib.util
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
JUDGE_DIR = HERE.parents[1] / "results" / "lw600" / "run49_judge"
APP_NAME = "lw600-r49g"
KEYS = ["anomia", "abandoned_utterances", "empty_speech", "semantic_paraphasias", "phonemic_paraphasias",
        "neologisms", "jargon", "perseverations", "stereotypies_automatisms", "short_simplified_utterances",
        "omission_bound_morphemes", "omission_function_words", "paragrammatism", "false_starts", "retracing",
        "conduite_dapproche", "meaning_unclear", "off_topic", "overall_communication_impairment"]
JUDGES = {
    "primary": {"outs": ("ratings_gemini.json", "gemini_raw.jsonl", "gemini_meta.json"), "fn": "judge", "which": "primary"},
    "strong": {"outs": ("ratings_gemini_strong.json", "gemini_strong_raw.jsonl", "gemini_strong_meta.json"),
               "fn": "judge", "which": "strong"},
    "patients": {"outs": ("patients_gemini_strong.json", "patients_gemini_strong_raw.jsonl",
                          "patients_gemini_strong_meta.json"), "fn": "patients", "which": "strong"},
}


def _judge_module():
    """The helpers (splitter, patient parser) live in the judge file; load it by path (modal not needed)."""
    spec = importlib.util.spec_from_file_location("r49g_helpers", HERE / "run49_gemini_judge.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def conventions_block(md):
    """From the heading 'Conventions that the rubric does not cover' up to (not including) the heading 'Output'."""
    lines = md.splitlines()
    start = next((i for i, l in enumerate(lines)
                  if l.lstrip("# ").startswith("Conventions that the rubric does not cover")), None)
    if start is None:
        raise SystemExit("conventions heading not found")
    end = next((i for i in range(start + 1, len(lines)) if lines[i].lstrip("# ").strip() == "Output"
                and lines[i].startswith("#")), None)
    if end is None:
        raise SystemExit("Output heading not found")
    return "\n".join(lines[start:end]).strip() + "\n"


def load_inputs(d=JUDGE_DIR):
    items = []
    for n, line in enumerate((d / "texts_blind.jsonl").read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        o = json.loads(line)
        for k in ("id", "prompt", "text"):
            if k not in o:
                raise SystemExit("texts_blind.jsonl line %d lacks %r" % (n, k))
        items.append({"id": str(o["id"]), "prompt": o["prompt"], "text": o["text"]})  # nothing else is sent
    if len({i["id"] for i in items}) != len(items):
        raise SystemExit("duplicate ids in texts_blind.jsonl")
    prompt = (d / "TAB_appendixD_prompt.txt").read_text(encoding="utf-8")
    conv = conventions_block((d / "JUDGE_INSTRUCTIONS_v1.md").read_text(encoding="utf-8"))
    system_text = prompt.rstrip("\n") + "\n\n" + conv
    run_id = hashlib.sha256(json.dumps([system_text, items], ensure_ascii=False).encode("utf-8")).hexdigest()[:12]
    return items, system_text, run_id


def load_patient_inputs(d=JUDGE_DIR, heading=None):
    jm = _judge_module()
    items = jm.split_patients((d / "patients_blind.md").read_text(encoding="utf-8"), heading or jm.PATIENT_HEADING)
    if not items:
        raise SystemExit("no patient sections found in patients_blind.md (heading pattern %r)" % (heading or jm.PATIENT_HEADING))
    system_text = (d / "PATIENT_INSTRUCTIONS_v1.md").read_text(encoding="utf-8")
    run_id = hashlib.sha256(json.dumps(["patients", system_text, items], ensure_ascii=False).encode("utf-8")).hexdigest()[:12]
    return items, system_text, run_id


def inputs_for(judge, d=JUDGE_DIR):
    if judge == "patients":
        return load_patient_inputs(d)
    items, system_text, run_id = load_inputs(d)
    return items, system_text, hashlib.sha256((judge + run_id).encode()).hexdigest()[:12]


def refuse_if_outputs_exist(judge="primary", d=JUDGE_DIR):
    for n in JUDGES[judge]["outs"]:
        if (d / n).exists():
            raise SystemExit("refusing to run: %s already exists" % (d / n))


def write_outputs(res, d, extra, judge="primary"):
    """res = the function's return value. Writes the judge's three files (exclusive create)."""
    refuse_if_outputs_exist(judge, d)
    n_main, n_raw, n_meta = JUDGES[judge]["outs"]
    if judge == "patients":
        good = [r["features"] for r in res["results"] if r["features"] is not None]
    else:
        good = [{"id": r["id"], "features": {k: r["features"][k] for k in KEYS}} for r in res["results"]
                if r["features"] is not None]
    with open(d / n_main, "x", encoding="utf-8") as f:
        json.dump(good, f, ensure_ascii=False, indent=1)
    with open(d / n_raw, "x", encoding="utf-8") as f:
        for r in res["results"]:
            f.write(json.dumps({"id": r["id"], "raw": r["raw"], "attempts": r["attempts"], "error": r.get("error")},
                               ensure_ascii=False) + "\n")
    n = res["n_texts"]
    meta = {"judge": judge, "model": res["model"], "model_reason": res["model_reason"], "n_texts": n,
            "n_valid": res["n_valid"], "n_invalid": res["n_invalid"], "share_valid": (res["n_valid"] / n) if n else None,
            "invalid_ids": [r["id"] for r in res["results"] if r["features"] is None],
            "usage_total": res.get("usage_total"), "usage_last_invocation": res.get("usage_this_invocation"),
            "temperature_dropped": res.get("temperature_dropped"), "key_variable_name": res.get("key_variable_name"),
            "pace_s": res.get("pace_s"), "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    meta.update(extra)
    with open(d / n_meta, "x", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)
    return meta


def cmd_start(a):
    import modal
    refuse_if_outputs_exist(a.judge)
    items, system_text, run_id = inputs_for(a.judge)
    J = JUDGES[a.judge]
    fn = modal.Function.from_name(APP_NAME, J["fn"])
    if J["fn"] == "judge":
        call = fn.spawn(items, system_text, run_id, a.pace, J["which"])
    else:
        call = fn.spawn(items, system_text, run_id, a.pace)
    rec = {"judge": a.judge, "call_id": call.object_id, "run_id": run_id, "n_texts": len(items), "pace_s": a.pace,
           "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "system_text_sha256": hashlib.sha256(system_text.encode("utf-8")).hexdigest()}
    p = JUDGE_DIR / ("gemini_call_%s_%s.json" % (a.judge, time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())))
    with open(p, "x", encoding="utf-8") as f:
        json.dump(rec, f, indent=1)
    print("spawned", a.judge, rec["call_id"], "run_id", run_id, "items", len(items), "->", p.name)


def cmd_fetch(a):
    import modal
    refuse_if_outputs_exist(a.judge)
    files = sorted(JUDGE_DIR.glob("gemini_call_%s_*.json" % a.judge))
    if not files:
        raise SystemExit("no gemini_call_%s_*.json; run `start %s` first" % (a.judge, a.judge))
    rec = json.loads(files[-1].read_text())
    call = modal.FunctionCall.from_id(rec["call_id"])
    try:
        res = call.get(timeout=a.wait)
    except TimeoutError:
        print("still running (call %s); try fetch again" % rec["call_id"])
        return
    meta = write_outputs(res, JUDGE_DIR, {"run_id": rec["run_id"], "started_utc": rec["started_utc"],
                                          "call_id": rec["call_id"], "system_text_sha256": rec["system_text_sha256"]},
                         a.judge)
    print(json.dumps({k: meta[k] for k in ("judge", "model", "n_texts", "n_valid", "n_invalid", "share_valid",
                                           "key_variable_name")}))


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("start")
    s.add_argument("judge", choices=list(JUDGES))
    s.add_argument("--pace", type=float, default=1.0, help="minimum seconds between API calls")
    s.set_defaults(f=cmd_start)
    f = sub.add_parser("fetch")
    f.add_argument("judge", choices=list(JUDGES))
    f.add_argument("--wait", type=float, default=150)
    f.set_defaults(f=cmd_fetch)
    a = ap.parse_args(argv)
    a.f(a)


if __name__ == "__main__":
    main()
