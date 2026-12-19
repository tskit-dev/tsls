"""Compare like-for-like end-to-end batch times and peak RSS."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator
import numpy as np

from score import write


def load(path):
    with path.open() as f:
        return {
            (r["mode"], int(r["n"])): r
            for r in csv.DictReader(f)
            if r["method"] == "tsls"
        }


old = load(Path(__file__).parent / "previous/f4bae1f/summary.csv")
new = load(Path("summary.csv"))
rows = []
for key, r in new.items():
    mode, n = key
    base = old[key]
    assert base["processed"] == r["processed"]
    row = dict(n=n, mode=mode)
    for k in ["wall_s", "cpu_s", "peak_mib"]:
        row["old_" + k] = float(base[k])
        row["new_" + k] = float(r[k])
    row["wall_speedup"] = row["old_wall_s"] / row["new_wall_s"]
    row["cpu_speedup"] = row["old_cpu_s"] / row["new_cpu_s"]
    row["memory_ratio"] = row["new_peak_mib"] / row["old_peak_mib"]
    rows.append(row)
write("speedup", rows)

fig, axes = plt.subplots(1, 3, figsize=(12, 4.6))
fig.subplots_adjust(left=0.065, right=0.975, bottom=0.22, top=0.72, wspace=0.31)
ink = "#152e41"
fig.text(
    0.06,
    0.89,
    "Chromosome 20   /   a8fa95e versus f4bae1f",
    fontsize=18,
    weight="bold",
    color=ink,
)
fig.text(
    0.06,
    0.795,
    "Four diploids or eight phased haplotypes per batch, including setup and output. The dashed line marks equal performance.",
    color=ink,
)
for ax, key, title in zip(
    axes,
    ["wall_speedup", "cpu_speedup", "memory_ratio"],
    ["Wall time speedup", "CPU time speedup", "Peak RSS ratio  (new / old)"],
):
    ax.set_xscale("log")
    ax.xaxis.set_minor_locator(NullLocator())
    ax.spines[:].set_visible(False)
    ax.tick_params(which="both", length=0, pad=6, colors=ink)
    ax.set_axisbelow(True)
    ax.grid(color="#dde6ea")
    ax.axhline(1, lw=1, ls="--", color="#606d7a")
    for mode, label, color, marker in [
        ("diploid", "Diploid", "#006d77", "o"),
        ("phased", "Haploid", "#3263b0", "s"),
    ]:
        values = [r for r in rows if r["mode"] == mode]
        n = np.array([r["n"] for r in values])
        ax.plot(
            n,
            [r[key] for r in values],
            color=color,
            lw=2,
            marker=marker,
            ms=7,
            mec="white",
            label=label,
        )
    ax.set_xticks(n, [f"{j // 1000}k" if j >= 1000 else str(j) for j in n])
    ax.set_ylim(bottom=min(0.75, ax.get_ylim()[0]), top=max(1.25, ax.get_ylim()[1]))
    ax.set_title(title, loc="left", pad=12, color=ink, weight="bold", size=11)
fig.legend(
    *axes[0].get_legend_handles_labels(),
    loc="upper right",
    bbox_to_anchor=(0.975, 0.965),
    ncol=2,
    frameon=False,
)
fig.text(
    0.52,
    0.08,
    "Reference haplotypes  (log scale)",
    ha="center",
    color=ink,
    weight="bold",
)
fig.savefig("speedup.png", dpi=180)
fig.savefig("speedup.pdf")
