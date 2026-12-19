"""CPU test of Run 58b's wrapper and launcher. Standard library only, no model, no Modal call.

  /usr/bin/python3 experiments/lw600/run58b_cputest.py       (from the workspace root; prints PASS or FAIL per check, exit code 1 on a failure;
                                                              the output is also written to results/lw600/run58b_cputest_log.txt)

The base chain (run53c_probe -> run53b -> run53 -> run52b -> run52 -> run48 -> run46 -> run34b -> run34, lesion_formats) imports with the
standard library only (torch, numpy and jsp are imported inside its functions), so it is imported as it is; nothing is stubbed.

What it checks
  A  The image of each Run 58b function is Run 53c's image, layer for layer, plus run53c_probe.py under CODE. run53c_probe.py and
     run58b_probe.py are executed against a recording stand-in for the modal module, so the two recipes are compared as built, not as text.
     Every local file exists (only where the workspace holds references/jspace-preference-v1; otherwise SKIP).
  B  The function settings (GPU, memory, CPU count, volumes, secret) equal Run 53c's, the timeouts are 420 s and 900 s.
  C  jpp_patch changes OLD.MODELS["qwen27"]["jlens"] and nothing else, and its recorder passes calls through unchanged.
  D  check_call refuses another model, another stage, a tag without "_r58", other conditions, old_path and paths.
  E  The lens path: run34_probe owns import_old and _OLD; the 53c-patched harness runs in run34_probe's namespace and reads the lens with the
     three lines the wrapper assumes; _run58b end to end on a stand-in base function and a stand-in old script in P34._OLD; a base function
     that loads another lens file makes the call fail; the four conditions are in Run 53's own order for qwen27, smoke and run.
  F  The launcher: cfg of both stages, timeouts and conditions against the probe's, the shared-cap arithmetic over both calls files, and every
     refusal rule (limits, smoke and review before production, the shared cap, an existing results directory, a failed listing).
"""
import hashlib
import importlib.util
import json
import os
import sys
import tempfile
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
WS = HERE.parents[1]
LOG_PATH = WS / "results" / "lw600" / "run58b_cputest_log.txt"
N = {"pass": 0, "fail": 0, "skip": 0}
LINES: list = []


def say(line: str) -> None:
    print(line, flush=True)
    LINES.append(line)


def check(name: str, ok: bool, detail: str = "") -> None:
    N["pass" if ok else "fail"] += 1
    say(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  [{detail}]" if detail and not ok else ""))


def skip(name: str, why: str) -> None:
    N["skip"] += 1
    say(f"SKIP  {name}  [{why}]")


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


def raises(fn, *a):
    try:
        fn(*a)
    except RuntimeError:
        return True
    return False


def main() -> int:
    P = load_with(fake_modal(), HERE / "run58b_probe.py", "run58b_probe_cputest")
    B = load_with(fake_modal(), HERE / "run53c_probe.py", "run53c_probe_cputest58b")

    # -------------------------------------------------------------------------------------------- A and B: image and function settings
    kw_base = B.app.functions["run53c"]
    b_build, b_local = split_steps(kw_base["image"].steps)
    have_v1 = (WS / "references" / "jspace-preference-v1").exists()
    for stage, fn in (("smoke", "twostep_smoke"), ("run", "twostep")):
        kw = P.app.functions[fn]
        m_build, m_local = split_steps(kw["image"].steps)
        check(f"A {stage}: build layers equal Run 53c's, in order", m_build == b_build, f"{m_build} vs {b_build}")
        want = b_local + [("add_local_file", str(HERE / "run53c_probe.py"), f"{P.CODE}/run53c_probe.py")]
        check(f"A {stage}: local files are Run 53c's, in order, plus run53c_probe.py at the end", m_local == want,
              f"extra {[s for s in m_local if s not in b_local]} missing {[s for s in b_local if s not in m_local]}")
        check(f"A {stage}: local files come after every build layer",
              [s[0] in ("add_local_dir", "add_local_file") for s in kw["image"].steps] == [False] * len(m_build) + [True] * len(m_local))
        if have_v1:
            check(f"A {stage}: every local file exists", all(os.path.exists(s[1]) for s in m_local), str([s[1] for s in m_local if not os.path.exists(s[1])]))
        else:
            skip(f"A {stage}: every local file exists", "references/jspace-preference-v1 is not in this workspace")
        same = all(repr(kw.get(k)) == repr(kw_base.get(k)) for k in ("gpu", "memory", "cpu", "volumes", "secrets", "startup_timeout", "scaledown_window"))
        check(f"B {stage}: GPU, memory, CPU, volumes, secret, startup timeout and scaledown equal Run 53c's", same,
              str({k: (kw.get(k), kw_base.get(k)) for k in ("gpu", "memory", "cpu", "volumes", "secrets")}))
        check(f"B {stage}: timeout {P.TIMEOUT[stage]} s", kw["timeout"] == {"smoke": 420, "run": 900}[stage] == P.TIMEOUT[stage]
              and kw["startup_timeout"] == 90 and kw["scaledown_window"] == 2 and kw["gpu"] == "H100" and kw["memory"] == 98304 and kw["cpu"] == 8)
    check("B app name and function names", P.app.name == "lw600-r58b" and sorted(P.app.functions) == ["twostep", "twostep_smoke"])
    loc = [s[1] for s in split_steps(P.app.functions["twostep"]["image"].steps)[1] if s[0] == "add_local_file" and s[2].startswith(P.CODE + "/") and s[1].startswith(str(HERE) + "/")]
    check("A every chain file but this wrapper is in the image under CODE (beside the old script)", sorted(os.path.basename(x) for x in loc) == sorted(f for f in P.CHAIN_FILES if f != "run58b_probe.py"))

    # -------------------------------------------------------------------------------------------- C: jpp_patch
    OLDs = types.SimpleNamespace()
    OLDs.MODELS = {"qwen27": {"model_id": "Qwen/Qwen3.6-27B", "jlens": ("repoA", "fileA.pt", ["rev1", "main"]), "n_layers": 64},
                   "gemma27": {"model_id": "google/gemma-3-27b-it", "jlens": ("repoG", "fileG.pt", ["main"])}}
    alias = OLDs.MODELS["qwen27"]
    q_before = {k: v for k, v in alias.items() if k != "jlens"}
    gem_before = json.dumps(OLDs.MODELS["gemma27"], sort_keys=True)
    seen = []
    OLDs._load_lens = lambda repo, filename, revisions: (seen.append((repo, filename, tuple(revisions))) or ("LENS", revisions[0]))
    loads = []
    before = P.jpp_patch(OLDs, loads)
    check("C the spec is changed in place (an alias of the inner dict sees it)", alias["jlens"] == (P.JPP[0], P.JPP[1], list(P.JPP[2])))
    check("C every other field of the qwen27 spec untouched", {k: v for k, v in alias.items() if k != "jlens"} == q_before)
    check("C the other model untouched", json.dumps(OLDs.MODELS["gemma27"], sort_keys=True) == gem_before)
    check("C the earlier spec is returned", before == {"jlens": ["repoA", "fileA.pt", ["rev1", "main"]], "model_id": "Qwen/Qwen3.6-27B"})
    out = OLDs._load_lens(*alias["jlens"])
    check("C the recorder passes the call through and returns the loader's value", out == ("LENS", "main") and seen == [(P.JPP[0], P.JPP[1], ("main",))])
    check("C the recorder notes repository, file and revision", loads == [{"repo": P.JPP[0], "file": P.JPP[1], "rev": "main"}])
    check("C the J++ spec", P.JPP == ("neuronpedia/jacobian-lens", "qwen3.6-27b/jpp/Salesforce-wikitext/Qwen3.6-27B_jpp_lens.pt", ["main"]))
    tang = WS / "paper_A" / "jabl" / "run_2x2_tang.py"
    if tang.exists():
        check("C the same repository and file appear in paper_A/jabl/run_2x2_tang.py", P.JPP[1] in tang.read_text() and P.JPP[0] in tang.read_text())
    else:
        skip("C the same repository and file appear in paper_A/jabl/run_2x2_tang.py", "file not in this workspace")

    # -------------------------------------------------------------------------------------------- D: check_call
    good = {"tag": "_r58jpp", "conds53": list(P.CONDS)}
    check("D a good call passes", not raises(P.check_call, "qwen27", "smoke", dict(good)) and not raises(P.check_call, "qwen27", "run", dict(good)))
    check("D another model is refused", raises(P.check_call, "gemma27", "smoke", dict(good)))
    check("D another stage is refused", raises(P.check_call, "qwen27", "test", dict(good)))
    check("D a tag without _r58 is refused", raises(P.check_call, "qwen27", "run", dict(good, tag="")) and raises(P.check_call, "qwen27", "run", {"conds53": list(P.CONDS)}))
    check("D other conditions are refused (missing, reordered, extra)", raises(P.check_call, "qwen27", "run", {"tag": "_r58jpp"})
          and raises(P.check_call, "qwen27", "run", dict(good, conds53=P.CONDS[::-1])) and raises(P.check_call, "qwen27", "run", dict(good, conds53=P.CONDS + ["MID|L0mean"])))
    check("D old_path and paths are refused", raises(P.check_call, "qwen27", "run", dict(good, old_path="/x.py")) and raises(P.check_call, "qwen27", "run", dict(good, paths={})))

    # -------------------------------------------------------------------------------------------- E: the lens path
    P34 = P.P34
    check("E run34_probe owns import_old and _OLD, and the chain shares one P34", hasattr(P34, "import_old") and isinstance(P34._OLD, dict)
          and P.P53C.P34 is P34 and P.P53.P34 is P34 and P.P53C.P53B.P34 is P34 and P34.import_old.__module__ == P34.__name__)
    fn, src, _, _ = P.P53C.build_run53c()
    check("E the 53c-patched harness runs in run34_probe's namespace (its import_old is P34.import_old)", fn.__globals__ is P34.__dict__
          and fn.__globals__["import_old"] is P34.import_old)
    check("E the patched harness reads the lens with the three lines the wrapper assumes (once each)",
          src.count('OLD = import_old(cfg.get("old_path"))') == 1 and src.count("spec = OLD.MODELS[model_key]") == 1
          and src.count('lens, lens_rev = OLD._load_lens(*spec["jlens"])') == 1 and src.count("import_old(") == 1)
    chain_src = {f: (HERE / f).read_text() for f in P.CHAIN_FILES if f not in ("run58b_probe.py",)}
    check("E no other chain file loads a lens through the old script or edits a MODELS spec", all(
        s.count("OLD._load_lens(") == (1 if f == "run34_probe.py" else 0) and ".MODELS[" not in s.replace("OLD.MODELS[model_key]", "").replace("spec = MODELS[model_key]", "")
        for f, s in chain_src.items()), str([f for f, s in chain_src.items() if "OLD._load_lens(" in s]))
    for sm in (True, False):
        order = P.P53.run_order53("qwen27", sm)
        check(f"E the four conditions are in Run 53's own {'smoke' if sm else 'run'} order for qwen27", all(c in order for c in P.CONDS) and P.CONDS[0] == order[0] == "clean")

    FAKE_OLD = types.ModuleType("fig22_old_standin")

    def e2e(cheat: bool):
        FAKE_OLD.MODELS = {"qwen27": {"model_id": "Qwen/Qwen3.6-27B", "jlens": ("neuronpedia/jacobian-lens", "old_jlens.pt", ["d2527", "main"])}}
        FAKE_OLD._load_lens = lambda repo, filename, revisions: ("LENS:" + filename, revisions[0])
        p = P34.PATHS34["old"] if os.path.exists(P34.PATHS34["old"]) else str(P34.WS / P34.OLD_REL)
        saved_old, saved_fn = dict(P34._OLD), P.P53C._run53c
        P34._OLD.clear()
        P34._OLD[p] = FAKE_OLD

        def fake_run53c(model_key, stage, cfg, hf_vol, res_vol):  # the harness's three lines, as the patched source has them
            OLD = P34.import_old(cfg.get("old_path"))
            spec = OLD.MODELS[model_key]
            lens, lens_rev = OLD._load_lens(*(("neuronpedia/jacobian-lens", "old_jlens.pt", ["main"]) if cheat else spec["jlens"]))
            return {"lens": lens, "lens_rev": lens_rev, "tag": cfg["tag"], "conds53": cfg["conds53"], "stage": stage, "lw600_run": "run53c"}

        P.P53C._run53c = fake_run53c
        try:
            return P._run58b("qwen27", "smoke", {"tag": "_r58jpp", "conds53": list(P.CONDS), "full_clean": False}, None, None), None
        except RuntimeError as e:
            return None, str(e)
        finally:
            P.P53C._run53c = saved_fn
            P34._OLD.clear()
            P34._OLD.update(saved_old)

    out, err = e2e(cheat=False)
    check("E the base function loads the J++ file through the old script's own loader", out is not None and out["lens"] == "LENS:" + P.JPP[1]
          and out["lens_rev"] == "main" and out["tag"] == "_r58jpp" and out["conds53"] == P.CONDS, str(err))
    r = (out or {}).get("run58b", {})
    check("E the result carries the run58b block (lens spec, loads, changes, code hashes)",
          r.get("lens_loads") == [{"repo": P.JPP[0], "file": P.JPP[1], "rev": "main"}] and r.get("lens_spec") == [P.JPP[0], P.JPP[1], ["main"]]
          and r.get("changes", {}).get("lens", {}).get("before", {}).get("jlens") == ["neuronpedia/jacobian-lens", "old_jlens.pt", ["d2527", "main"]]
          and r.get("changes", {}).get("conds53") == P.CONDS and set(r.get("code_sha256", {})) == set(P.CHAIN_FILES)
          and r.get("base_fn") == "_run53c" and r.get("base_file") == "run53c_probe.py" and r.get("test") == "twostep" and "wall_s_58b" in r)
    check("E the code hashes are the files' own", all(r.get("code_sha256", {}).get(f) == hashlib.sha256((HERE / f).read_bytes()).hexdigest() for f in P.CHAIN_FILES))
    out2, err2 = e2e(cheat=True)
    check("E a base function that loads another lens file makes the call fail", out2 is None and "not the J++ file" in str(err2), str(err2))
    saved_old, saved_fn = dict(P34._OLD), P.P53C._run53c
    P34._OLD.clear()
    P34._OLD[P34.PATHS34["old"] if os.path.exists(P34.PATHS34["old"]) else str(P34.WS / P34.OLD_REL)] = types.SimpleNamespace(
        MODELS={"qwen27": {"jlens": ("r", "f", ["main"])}}, _load_lens=lambda *a: ("L", "main"))
    P.P53C._run53c = lambda *a: {}
    try:
        ok = raises(P._run58b, "qwen27", "run", {"tag": "_r58jpp", "conds53": list(P.CONDS)}, None, None)
    finally:
        P.P53C._run53c = saved_fn
        P34._OLD.clear()
        P34._OLD.update(saved_old)
    check("E a base function that loads no lens makes the call fail", ok)

    # -------------------------------------------------------------------------------------------- F: the launcher
    L = load_with(None, HERE / "run58b_launch.py", "run58b_launch_cputest")
    check("F timeouts, model, conditions and tag agree with the probe", L.TIMEOUT == {"twostep": P.TIMEOUT} and L.STARTUP_TIMEOUT_S == P.STARTUP_TIMEOUT_S
          and L.MODEL == P.MODEL_KEY and L.CONDS == P.CONDS and P.TAG_MARK in L.TAG and L.APP == "lw600-r58b")
    check("F function names exist in the app", all(L.TESTS["twostep"]["fn"][s] in P.app.functions for s in ("smoke", "run")))
    check("F Run 58's timeouts", L.TIMEOUT58 == {"names": {"smoke": 360, "run": 1230}, "avoid": {"smoke": 1200, "run": 2400}, "swap": {"smoke": 420, "run": 1260}})
    if (HERE / "run58_probe.py").exists():
        P58 = load_with(None, HERE / "run58_probe.py", "run58_probe_cputest58b")
        check("F Run 58's timeouts equal run58_probe.TIMEOUT", L.TIMEOUT58 == P58.TIMEOUT)
    else:
        skip("F Run 58's timeouts equal run58_probe.TIMEOUT", "run58_probe.py is not beside this file")
    c = L.build_cfg("twostep", "smoke", L.TAG)
    check("F smoke cfg", c == {"tag": "_r58jpp", "t_max": 300.0, "t_hard": 350.0, "load_kill": 150, "conds53": P.CONDS, "full_clean": False}, str(c))
    c = L.build_cfg("twostep", "run", L.TAG)
    check("F run cfg", c == {"tag": "_r58jpp", "t_max": 720.0, "t_hard": 800.0, "load_kill": 150, "conds53": P.CONDS}, str(c))
    check("F t_hard is inside the Modal timeout and t_max below t_hard", all(L.LIMITS[s][0] < L.LIMITS[s][1] < L.TIMEOUT["twostep"][s] for s in ("smoke", "run")))
    check("F both cfgs pass the probe's check_call", not raises(P.check_call, "qwen27", "smoke", L.build_cfg("twostep", "smoke", L.TAG))
          and not raises(P.check_call, "qwen27", "run", L.build_cfg("twostep", "run", "_r58jppb")))
    check("F worst case arithmetic", abs(L.worst_usd("twostep", "smoke") - 0.8075) < 1e-9 and abs(L.worst_usd("twostep", "run") - 1.5675) < 1e-9)
    check("F call names and tags", L.split_name("twostep/smoke") == ("twostep", "smoke", "") and L.split_name("twostep/smoke_b") == ("twostep", "smoke", "b")
          and L.call_tag("") == "_r58jpp" and L.call_tag("b") == "_r58jppb")
    KNOWN = ["smoke", "run", "run_r53", "run_r53b", "run_r53c", "smoke_r53"]
    with tempfile.TemporaryDirectory() as td:
        L.CALLS = Path(td) / "run58b_calls.txt"
        L.CALLS58 = Path(td) / "run58_calls.txt"
        L.vol_dirs = lambda test: list(KNOWN)
        check("F with no calls files the committed worst case is 0", L.committed_usd() == 0.0)
        check("F a first smoke call may be spawned", L.refusal("twostep", "smoke") is None)
        check("F production is refused with no smoke call", "no smoke call" in str(L.refusal("twostep", "run")))
        L.CALLS58.write_text("# header\n" + "".join(f"spawned fc-5{i} {n} app=lw600-r58\n" for i, n in enumerate(
            ["names/smoke", "names/run", "avoid/smoke", "avoid/run", "swap/smoke", "swap/run"])) + "reviewed names/smoke 2026-12-12T00:00:00Z ok\n")
        check("F Run 58's six calls are committed at Run 58's timeouts (11.7325)", abs(L.committed58_usd() - 11.7325) < 1e-9, f"{L.committed58_usd()}")
        check("F Run 58's lines do not count as Run 58b calls", L.committed58b_usd() == 0.0 and L.next_name("twostep", "smoke")[1] == "")
        L.CALLS.write_text("# header\nspawned fc-1 twostep/smoke app=lw600-r58b\n")
        check("F production is refused with a smoke call and no review", "no review line" in str(L.refusal("twostep", "run")))
        check("F a review line in Run 58's file does not unlock Run 58b", "no review line" in str(L.refusal("twostep", "run")))
        check("F the next smoke call gets the letter b", L.next_name("twostep", "smoke")[:2] == ("twostep/smoke_b", "b"))
        with open(L.CALLS, "a") as f:
            f.write("reviewed twostep/smoke 2026-12-12T00:00:00Z fine\n")
        check("F production is allowed after a smoke call and a review", L.refusal("twostep", "run") is None)
        with open(L.CALLS, "a") as f:
            f.write("spawned fc-2 twostep/run app=lw600-r58b\n")
        check("F the shared committed worst case: 11.7325 + 0.8075 + 1.5675 = 14.1075", abs(L.committed_usd() - 14.1075) < 1e-9, f"{L.committed_usd()}")
        check("F a second production call is refused", "already has 1 call" in str(L.refusal("twostep", "run")))
        with open(L.CALLS, "a") as f:
            f.write("spawned fc-3 twostep/smoke_b app=lw600-r58b\n")
        check("F a third smoke call is refused", "already has 2 call" in str(L.refusal("twostep", "smoke")))
        L.CALLS.write_text("spawned fc-1 twostep/smoke app=lw600-r58b\n")
        cap = L.CAP_USD
        L.CAP_USD = L.committed_usd() + L.worst_usd("twostep", "smoke") - 0.001
        check("F a call that would pass the shared cap is refused", "above the shared" in str(L.refusal("twostep", "smoke")))
        L.CAP_USD = cap
        big = "".join(f"spawned fc-9{i} avoid/run app=lw600-r58\n" for i in range(8))  # 8 x 4.1975 = 33.58 > 30
        L.CALLS58.write_text(big)
        check("F Run 58's calls alone can exhaust the shared cap for Run 58b", "above the shared" in str(L.refusal("twostep", "smoke")))
        L.CALLS58.write_text("")
        L.vol_dirs = lambda test: list(KNOWN) + ["smoke_r58jppb"]
        check("F a call whose results directory exists is refused", "already exists" in str(L.refusal("twostep", "smoke")))
        L.vol_dirs = lambda test: None
        check("F a call is refused when the volume cannot be listed", "could not be listed" in str(L.refusal("twostep", "smoke")))
    check("F the launcher reads Run 58's calls file beside it", L.__dict__.get("HERE") is not None and Path(load_with(None, HERE / "run58b_launch.py", "r58bl2").CALLS58) == HERE / "run58_calls.txt")

    say(f"\n{N['pass']} checks passed, {N['fail']} failed, {N['skip']} skipped")
    say("sha256 of the files this test read:")
    for f in sorted(set(P.CHAIN_FILES) | {"run58b_launch.py", "run58b_cputest.py"}):
        say(f"  {hashlib.sha256((HERE / f).read_bytes()).hexdigest()}  {f}")
    return 1 if N["fail"] else 0


if __name__ == "__main__":
    try:
        rc = main()
    except Exception as e:  # noqa: BLE001
        import traceback

        say(traceback.format_exc())
        say(f"FAIL  the test stopped: {type(e).__name__}: {e}")
        rc = 1
    if LOG_PATH.parent.exists():
        LOG_PATH.write_text("\n".join(LINES) + "\n")
        print(f"log: {LOG_PATH}")
    sys.exit(rc)
