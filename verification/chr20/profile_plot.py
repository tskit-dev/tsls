"""Contrast fourth-target CPU profiles for both revisions."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator, FuncFormatter

with Path("profile.csv").open() as f:
    current = list(csv.DictReader(f))
with (Path(__file__).parent / "previous/f4bae1f/profile.csv").open() as f:
    previous = list(csv.DictReader(f))

ink = "#152e41"
fig, axes = plt.subplots(2, 2, figsize=(11, 8))
fig.subplots_adjust(
    left=0.085, right=0.97, bottom=0.14, top=0.81, wspace=0.22, hspace=0.41
)
fig.text(
    0.08,
    0.927,
    "tsls   /   CPU profile",
    fontsize=19,
    weight="bold",
    color=ink,
)
fig.text(
    0.08,
    0.875,
    "Chromosome 20   •   141,504 sites   •   One diploid or two independent haplotypes   •   Index construction excluded",
    color=ink,
)
sizes = sorted({int(r["n"]) for r in current})
for ax, key, title in zip(
    axes.flat,
    ["seconds", "instructions", "ipc", "mpki"],
    [
        "Solve time per pair (s)",
        "Instructions per pair (billions)",
        "Instructions per cycle",
        "Cache misses per 1,000 instructions",
    ],
):
    ax.set_xscale("log")
    ax.set_xticks(sizes, [f"{j // 1000}k" if j >= 1000 else str(j) for j in sizes])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.spines[:].set_visible(False)
    ax.tick_params(which="both", length=0, pad=6, colors=ink)
    ax.set_axisbelow(True)
    ax.grid(color="#dde6ea")
    for data, mode, color, label, marker in [
        (previous, "diploid", "#65a49e", "Diploid · f4bae1f", "o"),
        (current, "diploid", "#006d77", "Diploid · a8fa95e", "o"),
        (previous, "phased", "#839fce", "Pair · f4bae1f", "s"),
        (current, "phased", "#224899", "Pair · a8fa95e", "s"),
    ]:
        rows = sorted(
            (r for r in data if r["mode"] == mode and int(r["n"]) in sizes),
            key=lambda r: int(r["n"]),
        )
        values = [float(r[key]) / (1e9 if key == "instructions" else 1) for r in rows]
        ax.plot(
            sizes,
            values,
            color=color,
            lw=2,
            ls="--" if data is previous else "-",
            marker=marker,
            ms=7,
            mec="white",
            label=label,
        )
    if key in ("seconds", "instructions"):
        ax.set_yscale("log")
        ax.yaxis.set_minor_locator(NullLocator())
        ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:g}"))
    else:
        ax.set_ylim(bottom=0)
    ax.set_title(title, loc="left", pad=12, color=ink, weight="bold", size=11)
fig.legend(
    *axes[0, 0].get_legend_handles_labels(),
    loc="upper right",
    bbox_to_anchor=(0.98, 0.97),
    ncol=4,
    frameon=False,
    fontsize=8,
)
fig.text(
    0.52,
    0.06,
    "Reference haplotypes  (log scale)",
    ha="center",
    color=ink,
    weight="bold",
)
fig.savefig("profile.png", dpi=180)
fig.savefig("profile.pdf")
