"""Checks for experiments/lw600/run14b_meta.py and run14b_analyze.py that need no GPU: arms, bands and priors, option content words,
that Run 2, 4, 5 and 9c are only imported and every attribute used exists; with torch, the logging edits against Run 2's _mean_edit
and Run 9c's _rs_edit_u on a small fake lens (same residual edit, logged ids equal to the selected atoms at the logged positions);
the analysis end to end on a synthetic result.  /usr/bin/python3 experiments/lw600/run14b_test.py"""
import ast
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run14b_analyze as A  # noqa: E402
import run14b_meta as R  # noqa: E402

fails = []


def check(name, ok, extra=""):
    print(("PASS " if ok else "FAIL ") + name + (f"  {extra}" if extra else ""))
    if not ok:
        fails.append(name)


names = [a["name"] for a in R.ARMS]
check("arms", names == ["clean", "jin|29-59", "dis|29-59", "jin|29-39", "dis|29-39", "rs|29-59", "mms|29-59", "jin|29-49", "jin|50-59"], str(names))
check("labels", all(n in R.LABEL14B for n in names))
check("dis bands have priors and jin partners", all(a["band"] in R.KD_PRIOR and f"jin|{a['band']}" in names for a in R.ARMS if a["mode"] == "dis"))
check("content words", R.content_words("the University of Michigan") == ["University", "Michigan"] and R.content_words("George H. W. Bush") == ["George", "Bush"],
      str(R.content_words("George H. W. Bush")))
tree = ast.parse((HERE / "run14b_meta.py").read_text())


def names_of(path):
    t = ast.parse(Path(path).read_text())
    out = {n.name for n in ast.walk(t) if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
    out |= {x.id for n in ast.walk(t) if isinstance(n, ast.Assign) for x in n.targets if isinstance(x, ast.Name)}
    out |= {e.id for n in ast.walk(t) if isinstance(n, ast.Assign) for x in n.targets if isinstance(x, ast.Tuple) for e in x.elts if isinstance(e, ast.Name)}
    return out


for mod, fn in (("R2", "lesion_formats.py"), ("R4", "lesion_answers.py"), ("R5", "lesion_anomia.py"), ("R9C", "run9c_lesion.py")):
    used = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id == mod}
    assigned = [n for n in ast.walk(tree) if isinstance(n, (ast.Assign, ast.AugAssign)) and any(
        isinstance(t, ast.Attribute) and isinstance(t.value, ast.Name) and t.value.id == mod for t in (n.targets if isinstance(n, ast.Assign) else [n.target]))]
    check(f"{mod} never assigned", not assigned)
    missing = sorted(used - names_of(HERE / fn))
    check(f"{mod} attributes exist {missing}", not missing)
try:
    import torch
    have_torch = True
except ImportError:
    have_torch = False
if have_torch:
    import lesion_formats as R2
    import run9c_lesion as R9C

    class FakeOps:
        def __init__(self, V, D, seed=0):
            g = torch.Generator().manual_seed(seed)
            self.W = torch.randn(V, D, generator=g)
            self.g = torch.rand(D, generator=g) + 0.5
            self.Jm = torch.randn(D, D, generator=g) / D**0.5
            self.valid = torch.rand(V, generator=g) > 0.08

        def J(self, l):
            return self.Jm

        def readout(self, h, l):
            return ((h @ self.Jm.T) * self.g) @ self.W.T

        def atoms(self, l, ids, *, unit=True):
            v = (self.W[torch.as_tensor(ids)] * self.g) @ self.Jm
            return v / v.norm(dim=-1, keepdim=True).clamp_min(1e-12) if unit else v

        def atom_norms(self, l):
            return ((self.W * self.g) @ self.Jm).norm(dim=-1).clamp_min(1e-12)

    ops = FakeOps(600, 24)
    g = torch.Generator().manual_seed(1)
    lengths = torch.tensor([700, 489, 250])
    mask = torch.arange(700)[None, :] < lengths[:, None]
    resid = torch.randn(3, 700, 24, generator=g)
    exclude = torch.randint(0, 600, (3, 700, 10), generator=g)
    mu = torch.randn(2, 3, 24, generator=g) * 0.3
    cls, fo, JJ, norms = R2._position_classes(mask), torch.tensor([0, 1, 0]), ops.Jm @ ops.Jm.T, ops.atom_norms(5)
    logmask = torch.zeros_like(mask)
    for r in range(3):
        logmask[r, int(lengths[r]) - 1] = True
    buf = {}
    o1 = R2._mean_edit(ops, 5, 10, mask, exclude, "topk_mean_pos", mu, cls, fo, seed=0)(resid)
    o2 = R._jin_log(ops, R2, 5, 10, mask, exclude, mu, cls, fo, logmask=logmask, logbuf=buf)(resid)
    check("jin_log edit equals R2._mean_edit", float((o1 - o2).abs().max()) <= 1e-5 * float((o1 - resid).abs().max()))
    ok = True
    for r in range(3):
        h = resid[r, int(lengths[r]) - 1][None].float()
        ids, _ = R2._select_atoms(ops, h, 5, 10, exclude[r, int(lengths[r]) - 1][None])
        ok = ok and buf.get(5, {}).get(r) == ids[0].tolist()
    check("jin_log logs the selected ids at the last positions", ok and len(buf[5]) == 3)
    buf2 = {}
    o3 = R9C._rs_edit_u(ops, R2, 5, 10, 64, mask, exclude, mu, cls, fo, 0.3, JJ, norms)(resid)
    o4 = R._rs_log(ops, R2, R9C, 5, 10, 64, mask, exclude, mu, cls, fo, 0.3, JJ, norms, logmask=logmask, logbuf=buf2)(resid)
    check("rs_log edit equals Run 9c's _rs_edit_u", float((o3 - o4).abs().max()) <= 1e-5 * float((o3 - resid).abs().max()))
    check("rs_log logs 10 ids per logged position", len(buf2.get(5, {})) == 3 and all(len(v) == 10 for v in buf2[5].values()))
else:
    print("(torch not installed here; the fake-lens checks ran in the build container)")

# analysis end to end on a synthetic result
r = np.random.default_rng(0)
items, conds = [], {}
for i in range(90):
    fam = "memory" if i < 60 else "prompt"
    items.append({"item": i, "id": f"x{i:03d}", "family": fam, "kind": "fact" if i < 40 else ("prop" if i < 60 else "count"), "sub": "s", "order": i % 2,
                  "correct_letter": "A" if i % 2 == 0 else "B", "ids_correct": [1, 2], "ids_wrong": [3]})
for arm, sh in (("clean", 1.5), ("jin|29-59", 0.6), ("dis|29-59", 1.2), ("rs|29-59", 1.4)):
    rows = []
    for it in items:
        z = [r.normal(sh, 1.5), r.normal(-sh, 1.5)]
        row = {"z_fo": z, "mass_fo": [0.99, 0.99], "choice": "A" if z[it["order"]] > 0 else "B", "p10": float(r.random())}
        if it["family"] == "prompt":
            row["conf"] = float(4 + r.random())
        rows.append(row)
    conds[arm] = rows
syn = {"labels": R.LABEL14B, "items": items, "arms": list(conds), "conds": conds, "skipped": [], "text": {"arms": {}}, "kd": {}, "kd_search": {},
       "alpha": {}, "calibration": {}, "removed": {a: {"fo": 0.04} for a in conds}, "wall_s": 60, "usd_est": 0.07,
       "hits": {"jin|29-59": {str(i): [[31, 2, 0], [31, 0, 1]] for i in range(60)}}}
with tempfile.TemporaryDirectory() as td:
    A.RES = Path(td)
    (A.RES / "run14b_parts").mkdir()
    (A.RES / "run14b_parts" / "qwen27_synthetic.json").write_text(json.dumps(syn))
    A.main("synthetic", 50)
    out = json.loads((A.RES / "run14b_summary.json").read_text())
P = out["pool"]
check("accuracy falls with the shift", P["arms"]["fact"]["clean"]["acc"] > P["arms"]["fact"]["jin|29-59"]["acc"])
check("paired J minus dis present with CI", P["pairs"]["fact"]["jin|29-59 - dis|29-59"]["acc"]["ci"] is not None)
check("hit shares", abs(out["hits"]["jin|29-59"]["fact"]["layer_share_correct"] - 2 / 62) < 1e-3 and abs(out["hits"]["jin|29-59"]["fact"]["trial_share_any_wrong"] - 0.5) < 1e-9)
print(f"{len(fails)} failures")
sys.exit(1 if fails else 0)
