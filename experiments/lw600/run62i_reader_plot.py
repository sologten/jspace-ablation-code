"""Plot matched reader results from run62i_reader_contrast.py."""

import json
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parents[2] / "results/lw600/run62i"
s = json.loads((root / "reader_contrast.json").read_text())["matched"]
v = s["transfers"]
colors = ["#006B68", "#B64D26"]
ink = "#172D40"
fig = plt.figure(figsize=(11, 5.35), facecolor="white")
fig.text(
    0.04,
    0.92,
    "Changing the answer format changes which edits transfer",
    size=18,
    weight="bold",
    color=ink,
)
fig.text(
    0.04,
    0.855,
    f"Qwen3.6-27B   /   {s['n']} factual pairs correct in both formats   /   first-token scores",
    size=11,
    color="#465E70",
)
for col, (r, title) in enumerate(
    [("free", "Free answer"), ("pick", "A/B choice in both orders")]
):
    a = fig.add_axes([0.30 + col * 0.36, 0.21, 0.29, 0.54])
    a.set_title(
        title, loc="left", color=colors[col], fontsize=13, fontweight="bold", pad=9
    )
    a.set_xlim(0, 78)
    a.set_ylim(-0.5, 5.5)
    for y, (arm, label) in enumerate(
        [
            ("full_all_V", "Restore V at all later blocks"),
            ("full_all_K", "Restore K at all later blocks"),
            ("full_V", "Restore V at 27 and 31"),
            ("full_K", "Restore K at 27 and 31"),
            ("full", "Block-24 transplant"),
            ("swap", "Repeated J swap"),
        ]
    ):
        value = v[r][arm]
        a.barh(y, s["n"], height=0.46, color="#E8EEF2")
        a.barh(y, value, height=0.46, color=colors[col], alpha=1 if y >= 4 else 0.82)
        a.text(
            71,
            y,
            str(value),
            fontsize=12,
            ha="left",
            va="center",
            color=ink,
            fontweight="bold",
        )
        if not col:
            a.text(
                -3.8,
                y,
                label,
                ha="right",
                va="center",
                color=ink,
                fontsize=11,
                weight="bold" if y >= 4 else "normal",
            )
    for y in (1.5, 3.5):
        a.axhline(y, linewidth=0.8, color="#CBD8DF")
    a.axis("off")
fig.text(
    0.04,
    0.108,
    "The bottom four rows start with the full transplant and restore the original description keys (K) or values (V).",
    fontsize=10,
    color=ink,
)
fig.text(
    0.04,
    0.055,
    "Counts include new switches after restoration. “All later blocks” includes all ten later full-attention blocks.",
    fontsize=10,
    color="#465E70",
)
fig.savefig(root / "readers.png", dpi=180)
