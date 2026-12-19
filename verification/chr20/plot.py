"""Replot accuracy and resources from summary.csv."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

ink = "#152e41"
plt.rcParams.update(
    {
        "font.size": 10,
        "text.color": ink,
        "axes.titlecolor": ink,
        "xtick.color": ink,
        "ytick.color": ink,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.titlepad": 10,
        "axes.axisbelow": True,
        "pdf.fonttype": 42,
        **{f"axes.spines.{s}": False for s in ["top", "right", "left", "bottom"]},
    }
)
style = {"tsls": ("#006d77", "o", "tsls"), "beagle": ("#cc5429", "s", "Beagle 5.5")}


def panel(ax, key, title, data):
    sizes = sorted({int(r["n"]) for r in data})
    ax.set_title(title)
    ax.set_xscale("log")
    ax.set_xticks(sizes, [f"{n // 1000}k" if n >= 1000 else str(n) for n in sizes])
    ax.set_xlim(min(sizes) / 1.44, max(sizes) * 1.44)
    ax.tick_params(which="both", length=0, pad=6)
    ax.xaxis.set_minor_locator(NullLocator())
    ax.grid(color="#dde6ea", linewidth=0.75)
    for name, (color, marker, label) in style.items():
        rows = [r for r in data if r["method"] == name]

        def values(field):
            return np.array([float(r[field]) for r in rows])

        x = values("n")
        if key + "_low" in rows[0]:
            ax.fill_between(
                x,
                values(key + "_low"),
                values(key + "_high"),
                color=color,
                alpha=0.14,
                lw=0,
            )
        ax.plot(
            x,
            values(key),
            color=color,
            lw=2,
            marker=marker,
            ms=6,
            mec="white",
            label=label,
        )
    if key.endswith(("_s", "_mib")):
        ax.set_yscale("log")
        ax.yaxis.set_minor_locator(NullLocator())
        ax.yaxis.set_major_locator(
            FixedLocator([m * 10.0**e for e in range(-2, 6) for m in (1, 3)])
        )
        ax.yaxis.set_major_formatter(
            FuncFormatter(lambda y, _: f"{y:,.0f}" if y >= 1 else f"{y:g}")
        )
        if key == "total_mib":
            ax.set_yticks([200, 400, 800, 1600, 3200, 6400])
            ax.set_ylim(145, 7000)
    elif key == "ser_pct":
        ax.set_yscale("symlog", linthresh=0.001, linscale=0.55)
        ax.set_yticks(
            [0, 0.001, 0.01, 0.1, 1, 10], ["0", "0.001", "0.01", "0.1", "1", "10"]
        )
        ax.set_ylim(-0.0001, 12)
    elif key == "centered_r2":
        ax.set_ylim(top=1.01)
    else:
        ax.set_ylim(bottom=0)


def figure(data, mode):
    phased = mode == "phased"
    unit = "haplotype" if phased else "diploid"
    title = "Haploid imputation" if phased else "Joint phasing and imputation"
    fig, axes = plt.subplots(2, 3, figsize=(13.2, 8))
    fig.subplots_adjust(
        left=0.065, right=0.975, bottom=0.15, top=0.78, hspace=0.48, wspace=0.27
    )
    fig.text(0.06, 0.918, title, size=21, weight="bold")
    count = "8 phased haplotypes" if phased else "4 unphased diploids"
    fig.text(
        0.06,
        0.865,
        f"French Canadian ARG   /   Chromosome 20    •    {count}    •    28,402 typed sites    •    113,102 masked sites",
        size=11,
    )
    panels = [
        ("rmse", "Haplotype probability RMSE")
        if phased
        else ("ser_pct", "Switch error (%)"),
        ("dosage_rmse", "Diploid dosage RMSE"),
        ("centered_r2", f"Site-centred {'haplotype' if phased else 'dosage'} r²"),
        ("inference_per_target_s", f"Inference per {unit} (s)"),
        ("total_per_target_s", f"With export per {unit} (s)"),
        ("total_mib", "Peak memory (MiB)"),
    ]
    for ax, (key, label) in zip(axes.flat, panels):
        panel(ax, key, label, data)
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        loc="upper right",
        bbox_to_anchor=(0.975, 0.96),
        ncol=2,
        frameon=False,
        fontsize=12,
    )
    fig.text(
        0.52,
        0.072,
        "Reference haplotypes  (log scale)",
        ha="center",
        size=12,
        weight="bold",
    )
    note = (
        "Dosage sums the two allele probabilities."
        if phased
        else "Switch error is logarithmic above 0.001%."
    )
    fig.text(
        0.52,
        0.025,
        f"Shading shows 95% bootstrap intervals across four individuals. {note} Resource axes use log scales.",
        ha="center",
    )
    return fig


def relative_time(data):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.4), sharey=True)
    fig.subplots_adjust(left=0.065, right=0.97, bottom=0.20, top=0.72, wspace=0.10)
    fig.text(
        0.055, 0.90, "tsls wall time relative to Beagle 5.5", fontsize=19, weight="bold"
    )
    fig.text(
        0.055,
        0.826,
        "Chromosome 20    •    1× means equal time. Above 1×, Beagle was faster.",
    )
    sizes = sorted({int(r["n"]) for r in data})
    results = []
    for ax, mode, title in zip(
        axes,
        ["diploid", "phased"],
        ["Joint phasing and imputation", "Haploid imputation"],
    ):
        rows = {(int(r["n"]), r["method"]): r for r in data if r["mode"] == mode}
        ax.set_title(title)
        ax.set_xscale("log")
        ax.set_xticks(sizes, [f"{n // 1000}k" if n >= 1000 else str(n) for n in sizes])
        ax.set_xlim(min(sizes) / 1.65, max(sizes) * 1.65)
        ax.xaxis.set_minor_locator(NullLocator())
        ax.tick_params(length=0, pad=7)
        ax.set_yticks(range(6), [f"{i}×" for i in range(6)])
        ax.set_ylim(0, 5.65)
        ax.grid(color="#e0e8ec")
        ax.axhline(1, color=ink, ls="--", lw=1)
        for n in sizes:
            a, b = rows[n, "tsls"], rows[n, "beagle"]
            assert a["processed"] == b["processed"]
            results.append(
                dict(
                    n=n,
                    mode=mode,
                    **{
                        k: float(a[field]) / float(b[field])
                        for k, field in [
                            ("including_export", "total_s"),
                            ("excluding_export", "wall_s"),
                        ]
                    },
                )
            )
        for key, label, color, marker, offset in [
            ("including_export", "Including VCF export", "#006d77", "o", -16),
            ("excluding_export", "Excluding VCF export", "#bd4a24", "s", 9),
        ]:
            y = [r[key] for r in results if r["mode"] == mode]
            ax.plot(
                sizes,
                y,
                label=label,
                color=color,
                marker=marker,
                lw=2.3,
                ms=7,
                mec="white",
            )
            for x, v in zip(sizes, y):
                ax.annotate(
                    f"{v:.2f}×",
                    (x, v),
                    xytext=(0, offset),
                    textcoords="offset points",
                    ha="center",
                    color=color,
                    fontsize=9,
                    weight="bold",
                )
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="upper right",
        bbox_to_anchor=(0.975, 0.965),
        frameon=False,
    )
    fig.text(
        0.51,
        0.073,
        "Reference haplotypes  (log scale)",
        ha="center",
        weight="bold",
        size=12,
    )
    with open("relative.csv", "w") as f:
        writer = csv.DictWriter(f, fieldnames=results[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)
    return fig


with Path("summary.csv").open() as f:
    summary = list(csv.DictReader(f))
with PdfPages("scaling.pdf") as pdf:
    fig = relative_time(summary)
    fig.savefig("relative.png", dpi=180)
    pdf.savefig(fig)
    plt.close(fig)
    for mode, name in [("diploid", "scaling"), ("phased", "haploid")]:
        fig = figure([r for r in summary if r["mode"] == mode], mode)
        fig.savefig(name + ".png", dpi=180)
        pdf.savefig(fig)
        plt.close(fig)
