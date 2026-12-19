"""CPU unit tests for Run 61 (Birth/Death 96-pair country J-swap + continent rule)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

sys.modules["modal"] = None
import run61_bd_swap as P61  # noqa: E402
import run61_launch as L61  # noqa: E402


def main():
    doc = json.loads((HERE / "data" / "run57_rows_v1.json").read_text())
    pairs = doc["pairs"]
    assert len(pairs) == 96
    items = P61.build_bd_items(pairs)
    assert len(items) == 192
    n_rule = sum(1 for it in items if it["diff_cont"])
    assert n_rule == 94, f"Expected 94 cross-continent items (47 pairs), got {n_rule}"
    for it in items:
        assert it["desc"].lower() in it["br_prompt"].lower()
        assert it["desc"].lower() in it["name_prompt"].lower()
        assert it["desc"].lower() in it["pick_tpl"].lower()
        if it["diff_cont"]:
            assert it["desc"].lower() in it["rule_tpl"].lower()
            assert it["cont_B"] != it["cont_Bp"]

    # Check parse_cond
    assert P61.parse_cond("J|24-39")["layers"] == list(range(24, 40))
    assert P61.parse_cond("J|w32")["layers"] == [32, 33, 34, 35]
    assert P61.parse_cond("J|28-59")["layers"] == list(range(28, 60))

    # Check summarize_ab
    assert P61.summarize_ab(5.0, -5.0)["pick_orig_both"] == 1
    assert P61.summarize_ab(5.0, -5.0)["lo_swap"] == -5.0
    assert P61.summarize_ab(-4.0, 4.0)["pick_swap_both"] == 1
    assert P61.summarize_ab(-4.0, 4.0)["lo_swap"] == 4.0

    # Check launcher guards
    assert L61.refusal("smoke", check_vol=False) is None
    assert L61.refusal("run", check_vol=False) is not None
    print(f"ALL RUN 61 CPU TESTS PASSED (96 pairs, 192 items, {n_rule} cross-continent rule items).")


if __name__ == "__main__":
    main()
