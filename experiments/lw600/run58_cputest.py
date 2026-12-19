"""CPU test of Run 58's wrapper and launcher. Standard library only, no model, no Modal call.

  /usr/bin/python3 experiments/lw600/run58_cputest.py        (from the workspace root; prints PASS or FAIL per check, exit code 1 on a failure)

What it checks
  A  The image of each Run 58 function is the base probe's image, layer for layer, plus the base probe's own file under CODE. The base
     probes and run58_probe.py are executed against a recording stand-in for the modal module, so the two recipes are compared as built,
     not as text. Every local file of every recipe exists.
  B  The function settings (GPU, memory, CPU count, volumes, secret) equal the base functions', and the timeouts equal the tables.
  C  jpp_patch changes the lens spec of qwen27 and nothing else, and its recorder passes calls through unchanged.
  D  check_call refuses another model, another stage and a tag without "_r58".
  E  _run58 end to end on stand-in base probes: the base function loads the J++ file through its own loader, the result carries the run58
     block, a base probe that loads another lens file makes the call fail, and for names the two text flags go from "none" to "chat".
  F  The launcher: cfg of every call against the base launchers' own, the arms of names against the base probe's order, timeouts against
     the probe's table, the worst-case arithmetic, and every refusal rule (limits, smoke and review before production, cap, an existing
     results directory, a failed listing).
"""
import importlib.util
import json
import os
import sys
import tempfile
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
WS = HERE.parents[1]
N = {"pass": 0, "fail": 0}


def check(name: str, ok: bool, detail: str = "") -> None:
    N["pass" if ok else "fail"] += 1
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  [{detail}]" if detail and not ok else ""), flush=True)


# ------------------------------------------------------------------------------------------------ a recording stand-in for modal
class _Image:
    def __init__(self, steps=None):
        self.steps = list(steps or [])

    def _add(self, *step):
        return _Image(self.steps + [step])

    @staticmethod
    def debian_slim(python_version=None):
        return _Image([("debian_slim", python_version)])

    def apt_install(self, *pk):
        return self._add("apt_install", tuple(pk))

    def pip_install(self, *pk):
        return self._add("pip_install", tuple(pk))

    def env(self, d):
        return self._add("env", tuple(sorted(d.items())))

    def add_local_dir(self, src, dst):
        return self._add("add_local_dir", str(src), str(dst))

    def add_local_file(self, src, dst):
        return self._add("add_local_file", str(src), str(dst))


class _Named:
    def __init__(self, kind, name):
        self.kind, self.name = kind, name

    def __repr__(self):
        return f"{self.kind}:{self.name}"


class _App:
    def __init__(self, name):
        self.name, self.functions = name, {}

    def function(self, **kw):
        def deco(f):
            self.functions[f.__name__] = kw
            return f

        return deco


def fake_modal():
    m = types.ModuleType("modal")
    m.App = _App
    m.Image = _Image
    m.Volume = types.SimpleNamespace(from_name=lambda name, create_if_missing=False: _Named("volume", name))
    m.Secret = types.SimpleNamespace(from_name=lambda name: _Named("secret", name))
    return m


def load_with(modal_obj, path: Path, modname: str):
    """execute a file as a module with sys.modules['modal'] set to modal_obj (None hides Modal)"""
    real = sys.modules.get("modal", "absent")
    sys.modules["modal"] = modal_obj
    try:
        spec = importlib.util.spec_from_file_location(modname, path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    finally:
        if real == "absent":
            sys.modules.pop("modal", None)
        else:
            sys.modules["modal"] = real
    return mod


def split_steps(steps):
    build = [s for s in steps if s[0] not in ("add_local_dir", "add_local_file")]
    local = [s for s in steps if s[0] in ("add_local_dir", "add_local_file")]
    return build, local


P58 = load_with(fake_modal(), HERE / "run58_probe.py", "run58_probe_cputest")
BASE_FN = {"names": ("run44_probe.py", "run44"), "avoid": ("run12a_avoid.py", "run12a"), "swap": ("run45_probe.py", "run45")}
BASES = {}

# ------------------------------------------------------------------------------------------------ A and B: images and function settings
for test, (fname, fn_name) in BASE_FN.items():
    B = load_with(fake_modal(), HERE / fname, f"{fname[:-3]}_cputest58")
    BASES[test] = B
    kw_base = B.app.functions[fn_name]
    b_build, b_local = split_steps(kw_base["image"].steps)
    for stage, fn58 in (("smoke", f"{test}_smoke"), ("run", test)):
        kw = P58.app.functions[fn58]
        m_build, m_local = split_steps(kw["image"].steps)
        check(f"A {test}/{stage}: build layers equal the base image's, in order", m_build == b_build, f"{m_build} vs {b_build}")
        extra = [s for s in m_local if s not in b_local]
        missing = [s for s in b_local if s not in m_local]
        want_extra = [("add_local_file", str(HERE / fname), f"{P58.CODE}/{fname}")]
        check(f"A {test}/{stage}: local files are the base image's plus the base probe", extra == want_extra and not missing, f"extra {extra} missing {missing}")
        check(f"A {test}/{stage}: every local file exists", all(os.path.exists(s[1]) for s in m_local), str([s[1] for s in m_local if not os.path.exists(s[1])]))
        check(f"A {test}/{stage}: local files come after every build layer",
              [s[0] in ("add_local_dir", "add_local_file") for s in kw["image"].steps] == [False] * len(m_build) + [True] * len(m_local))
        same = all(repr(kw.get(k)) == repr(kw_base.get(k)) for k in ("gpu", "memory", "cpu", "volumes", "secrets"))
        check(f"B {test}/{stage}: GPU, memory, CPU, volumes and secret equal the base function's", same,
              str({k: (kw.get(k), kw_base.get(k)) for k in ("gpu", "memory", "cpu", "volumes", "secrets")}))
        check(f"B {test}/{stage}: timeout {P58.TIMEOUT[test][stage]} s and startup timeout {P58.STARTUP_TIMEOUT_S} s",
              kw["timeout"] == P58.TIMEOUT[test][stage] and kw["startup_timeout"] == P58.STARTUP_TIMEOUT_S == 90 and kw.get("scaledown_window") == 2)
    check(f"A {test}: the base function and file named in BASE exist", hasattr(B, P58.BASE[test]["fn"]) and P58.BASE[test]["file"] == fname)
check("B app name and function names", P58.app.name == "lw600-r58" and sorted(P58.app.functions) == ["avoid", "avoid_smoke", "names", "names_smoke", "swap", "swap_smoke"])
check("B names and swap timeouts are the base launchers'", P58.TIMEOUT["names"] == {"smoke": 360, "run": 1230} and P58.TIMEOUT["swap"] == {"smoke": 420, "run": 1260})

# ------------------------------------------------------------------------------------------------ C: jpp_patch
R2s = types.SimpleNamespace()
R2s.MODELS = {"qwen27": {"model_id": "Qwen/Qwen3.6-27B", "jlens": ("repoA", "fileA.pt", ["rev1", "main"]), "band": list(range(29, 60))},
              "gemma27": {"model_id": "google/gemma-3-27b-it", "jlens": ("repoG", "fileG.pt", ["main"]), "band": list(range(24, 58))}}
alias = R2s.MODELS["qwen27"]
gem_before = json.dumps(R2s.MODELS["gemma27"], sort_keys=True)
seen = []
R2s._load_lens = lambda repo, filename, revisions: (seen.append((repo, filename, tuple(revisions))) or ("LENS", revisions[0]))
loads = []
before = P58.jpp_patch(R2s, loads)
check("C the spec is changed in place (an alias of the inner dict sees it)", alias["jlens"] == (P58.JPP[0], P58.JPP[1], list(P58.JPP[2])))
check("C model id and band untouched", alias["model_id"] == "Qwen/Qwen3.6-27B" and alias["band"] == list(range(29, 60)))
check("C the other model untouched", json.dumps(R2s.MODELS["gemma27"], sort_keys=True) == gem_before)
check("C the earlier spec is returned", before == {"jlens": ["repoA", "fileA.pt", ["rev1", "main"]], "model_id": "Qwen/Qwen3.6-27B", "band": [29, 59, 31]})
out = R2s._load_lens(*alias["jlens"])
check("C the recorder passes the call through and returns the loader's value", out == ("LENS", "main") and seen == [(P58.JPP[0], P58.JPP[1], ("main",))])
check("C the recorder notes repository, file and revision", loads == [{"repo": P58.JPP[0], "file": P58.JPP[1], "rev": "main"}])
check("C the J++ file is the one the 2026-11-29 runs used", P58.JPP == ("neuronpedia/jacobian-lens", "qwen3.6-27b/jpp/Salesforce-wikitext/Qwen3.6-27B_jpp_lens.pt", ["main"]))
tang = (WS / "paper_A" / "jabl" / "run_2x2_tang.py")
check("C the same repository and file appear in paper_A/jabl/run_2x2_tang.py", tang.exists() and P58.JPP[1] in tang.read_text() and P58.JPP[0] in tang.read_text())


# ------------------------------------------------------------------------------------------------ D: check_call
def raises(fn, *a):
    try:
        fn(*a)
    except RuntimeError:
        return True
    return False


check("D a good call passes", not raises(P58.check_call, "names", "qwen27", "smoke", {"tag": "_r58jpp"}))
check("D another model is refused", raises(P58.check_call, "names", "gemma27", "smoke", {"tag": "_r58jpp"}))
check("D another stage is refused", raises(P58.check_call, "names", "qwen27", "test", {"tag": "_r58jpp"}))
check("D a tag without _r58 is refused", raises(P58.check_call, "avoid", "qwen27", "run", {"tag": ""}) and raises(P58.check_call, "swap", "qwen27", "run", {}))
check("D an unknown test is refused", raises(P58.check_call, "pairs", "qwen27", "run", {"tag": "_r58jpp"}))

# ------------------------------------------------------------------------------------------------ E: _run58 end to end on stand-in probes
FAKE_R2 = '''
MODELS = {"qwen27": {"model_id": "Qwen/Qwen3.6-27B", "jlens": ("neuronpedia/jacobian-lens", "old_jlens.pt", ["d2527", "main"]), "band": list(range(29, 60))}}
def _load_lens(repo, filename, revisions):
    return ("LENS:" + filename, revisions[0])
'''
FAKE_BASE = '''
import os, sys
CODE = os.path.dirname(os.path.abspath(__file__))
J_CHAT, RS44, ZARM = "jin|29-59|k10|chat", "rs|29-59|k10|chat", "jz|28-59|k10|zero"
SPEC = {J_CHAT: {"text": "none"}, RS44: {"text": "none"}, ZARM: {"text": "chat"}}
def _mods():
    if CODE not in sys.path:
        sys.path.insert(0, CODE)
    import lesion_formats as R2
    return (R2,)
def FN(model_key, stage, cfg, hf_vol, res_vol):
    R2 = _mods()[0]
    spec = R2.MODELS[model_key]
    lens, rev = R2._load_lens(*LOADSPEC(spec))
    return {"lens": lens, "lens_rev": rev, "tag": cfg["tag"], "stage": stage, "text": {k: v["text"] for k, v in SPEC.items()}}
'''


def e2e(test: str, cheat: bool):
    with tempfile.TemporaryDirectory() as td:
        Path(td, "lesion_formats.py").write_text(FAKE_R2)
        loadspec = '("neuronpedia/jacobian-lens", "old_jlens.pt", ["main"])' if cheat else 'spec["jlens"]'
        src = FAKE_BASE.replace("FN", P58.BASE[test]["fn"]).replace("LOADSPEC(spec)", loadspec)
        Path(td, P58.BASE[test]["file"]).write_text(src)
        for f in P58.CODE_FILES[test]:
            if not Path(td, f).exists():
                Path(td, f).write_text("# stand-in\n")
        sys.modules.pop("lesion_formats", None)
        try:
            return P58._run58(test, "qwen27", "smoke", {"tag": "_r58jpp"}, None, None, code_dir=td), None
        except RuntimeError as e:
            return None, str(e)
        finally:
            sys.modules.pop("lesion_formats", None)
            if td in sys.path:
                sys.path.remove(td)


for test in ("names", "avoid", "swap"):
    out, err = e2e(test, cheat=False)
    ok = out is not None and out["lens"] == "LENS:" + P58.JPP[1] and out["lens_rev"] == "main" and out["tag"] == "_r58jpp"
    check(f"E {test}: the base function loads the J++ file through its own loader", ok, str(err))
    r = (out or {}).get("run58", {})
    check(f"E {test}: the result carries the run58 block (lens spec, loads, changes, code hashes)",
          r.get("lens_loads") == [{"repo": P58.JPP[0], "file": P58.JPP[1], "rev": "main"}] and r.get("lens_spec") == [P58.JPP[0], P58.JPP[1], ["main"]]
          and r.get("changes", {}).get("lens", {}).get("before", {}).get("jlens") == ["neuronpedia/jacobian-lens", "old_jlens.pt", ["d2527", "main"]]
          and set(r.get("code_sha256", {})) >= set(P58.CODE_FILES[test]) | {"run58_probe.py"} and r.get("base_fn") == P58.BASE[test]["fn"])
    if test == "names":
        check("E names: the text flag of the mean reset and of its random control goes from none to chat, the zero reset's stays",
              out is not None and out["text"] == {"jin|29-59|k10|chat": "chat", "rs|29-59|k10|chat": "chat", "jz|28-59|k10|zero": "chat"}
              and r["changes"]["text_pass"] == {"jin|29-59|k10|chat": ["none", "chat"], "rs|29-59|k10|chat": ["none", "chat"]})
    else:
        check(f"E {test}: no text flag is touched", out is not None and "text_pass" not in r.get("changes", {}) and out["text"]["jin|29-59|k10|chat"] == "none")
    out2, err2 = e2e(test, cheat=True)
    check(f"E {test}: a base function that loads another lens file makes the call fail", out2 is None and "not the J++ file" in str(err2), str(err2))
B44 = BASES["names"]
check("E names: the real run44_probe has the two arms and their text flag is none", all(B44.SPEC[getattr(B44, a)].get("text") == "none" for a in P58.NAMES_TEXT_ARMS)
      and B44.SPEC[B44.ZARM].get("text") == "chat")
for test, (fname, _) in BASE_FN.items():
    src = (HERE / fname).read_text()
    check(f"E {test}: the base function reads the spec and loads the lens as the wrapper assumes (one line each)",
          src.count("spec = R2.MODELS[model_key]") == 1 and src.count('R2._load_lens(*spec["jlens"])') == 1 and src.count("import lesion_formats as R2") >= (0 if test == "swap" else 1))
check("E swap: Run 45 reaches lesion_formats through run25_probe._mods (plain import)", "import lesion_formats as R2" in (HERE / "run25_probe.py").read_text())

# ------------------------------------------------------------------------------------------------ F: the launcher
L = load_with(None, HERE / "run58_launch.py", "run58_launch_cputest")
check("F timeouts equal the probe's table", L.TIMEOUT == P58.TIMEOUT and L.STARTUP_TIMEOUT_S == P58.STARTUP_TIMEOUT_S and L.MODEL == P58.MODEL_KEY and P58.TAG_MARK in L.TAG)
check("F function names exist in the app", all(L.TESTS[t]["fn"][s] in P58.app.functions for t in L.TESTS for s in ("smoke", "run")))
L44 = load_with(None, HERE / "run44_launch.py", "run44_launch_cputest58")
L45 = load_with(None, HERE / "run45_launch.py", "run45_launch_cputest58")
for stage in ("smoke", "run"):
    c = L.build_cfg("names", stage, L.TAG)
    b = L44.build_cfg(stage)
    check(f"F names/{stage}: cfg is run44_launch.build_cfg with the tag and the arms", {k: v for k, v in c.items() if k not in ("tag", "arms")} == {k: v for k, v in b.items() if k != "tag"}
          and c["tag"] == "_r58jpp" and c["arms"] == L.NAMES_ARMS and b["tag"] == "")
    c = L.build_cfg("swap", stage, L.TAG)
    check(f"F swap/{stage}: cfg is run45_launch.build_cfg with the tag", c == L45.build_cfg(stage, "_r58jpp") and c["tag"] == "_r58jpp")
    c = L.build_cfg("avoid", stage, L.TAG)
    check(f"F avoid/{stage}: cfg is Run 12a's (tag and t_max)", c == {"tag": "_r58jpp", "t_max": {"smoke": 900.0, "run": 1800.0}[stage]})
    check(f"F names/{stage}: t_hard is inside the Modal timeout", L.build_cfg("names", stage, L.TAG)["t_hard"] < L.TIMEOUT["names"][stage]
          and L.build_cfg("swap", stage, L.TAG)["t_hard"] < L.TIMEOUT["swap"][stage] and L.AVOID_T_MAX[stage] < L.TIMEOUT["avoid"][stage])
calls12a = (HERE / "run12a_calls.txt").read_text()
check("F avoid: Run 12a's own calls used t_max 900 (smoke) and 1800 (run)", '"t_max":900.0' in calls12a and '"t_max":1800.0' in calls12a)
check("F names: the arms are the first four of the base probe's order, the logit-lens arm left out",
      L.NAMES_ARMS == B44.ORDER_C[:4] == ["clean", B44.J_CHAT, B44.RS44, B44.ZARM] and len(B44.ORDER_C) == 5 and B44.SPEC[B44.ORDER_C[4]]["mode"] == "ll")
check("F worst case arithmetic", abs(L.worst_usd("names", "smoke") - (360 + 90) / 60 * 0.095) < 1e-12 and abs(L.worst_usd("avoid", "run") - (2400 + 90) / 60 * 0.095) < 1e-12)
tot = sum(L.worst_usd(t, s) for t in L.TESTS for s in ("smoke", "run"))
check(f"F one smoke and one production call of every test is under the cap (worst case ${tot:.3f}, cap ${L.CAP_USD:.2f})", tot < L.CAP_USD == 30.0)
check("F call names and tags", L.split_name("names/smoke") == ("names", "smoke", "") and L.split_name("avoid/smoke_b") == ("avoid", "smoke", "b")
      and L.call_tag("") == "_r58jpp" and L.call_tag("b") == "_r58jppb")
KNOWN = {"names": ["smoke", "run", "smk_r49", "run_r49", "run_r50anchor", "run_r50banchor", "smk_r51", "run_r51", "smk_r51c", "smk_r51d", "smk_r54", "smk_r51e",
                   "run_r51e", "run_r54", "smk_r51f", "run_r51f"], "avoid": ["smoke", "smoke_b", "run"], "swap": ["smoke", "run"]}
with tempfile.TemporaryDirectory() as td:
    L.CALLS = Path(td) / "calls.txt"
    L.vol_dirs = lambda test: list(KNOWN[test])
    check("F a first smoke call may be spawned for every test", all(L.refusal(t, "smoke") is None for t in L.TESTS))
    check("F production is refused with no smoke call", all("no smoke call" in str(L.refusal(t, "run")) for t in L.TESTS))
    L.CALLS.write_text("# header\nspawned fc-1 names/smoke app=x\n")
    check("F production is refused with a smoke call and no review", "no review line" in str(L.refusal("names", "run")))
    check("F the next smoke call gets the letter b", L.next_name("names", "smoke")[:2] == ("names/smoke_b", "b"))
    with open(L.CALLS, "a") as f:
        f.write("reviewed names/smoke 2026-12-12T00:00:00Z fine\n")
    check("F production is allowed after a smoke call and a review", L.refusal("names", "run") is None)
    check("F a review of one test does not unlock another", "no smoke call" in str(L.refusal("avoid", "run")))
    with open(L.CALLS, "a") as f:
        f.write("spawned fc-2 names/run app=x\nspawned fc-3 names/smoke_b app=x\n")
    check("F a second production call is refused", "already has 1 call" in str(L.refusal("names", "run")))
    check("F a third smoke call is refused", "already has 2 call" in str(L.refusal("names", "smoke")))
    check("F the committed worst case sums the logged calls", abs(L.committed_usd() - (2 * L.worst_usd("names", "smoke") + L.worst_usd("names", "run"))) < 1e-9)
    cap = L.CAP_USD
    L.CAP_USD = L.committed_usd() + 0.01
    check("F a call that would pass the cap is refused", "above the" in str(L.refusal("avoid", "smoke")))
    L.CAP_USD = cap
    L.vol_dirs = lambda test: list(KNOWN[test]) + ["smoke_r58jpp"]
    check("F a call whose results directory exists is refused", "already exists" in str(L.refusal("avoid", "smoke")))
    L.vol_dirs = lambda test: None
    check("F a call is refused when the volume cannot be listed", "could not be listed" in str(L.refusal("swap", "smoke")))
check("F the new tag is not the name of any directory seen on the volume on 2026-12-12", all(not any("_r58" in d for d in v) for v in KNOWN.values()))

print(f"\n{N['pass']} checks passed, {N['fail']} failed")
import hashlib

print("sha256 of the files this test read:")
for f in sorted({"run58_probe.py", "run58_launch.py", "run58_cputest.py", "run44_launch.py", "run45_launch.py", "run25_probe.py"} | {x for v in P58.CODE_FILES.values() for x in v}):
    print(f"  {hashlib.sha256((HERE / f).read_bytes()).hexdigest()}  {f}")
sys.exit(1 if N["fail"] else 0)
