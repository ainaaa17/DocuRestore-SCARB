
import csv
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt


# =====================================================
# CONFIGURATION
# =====================================================

BASE_DIR = Path(__file__).resolve().parent

INPUT_DIR = BASE_DIR / "standardised_benchmark"

OUTPUT_DIR = BASE_DIR / "standardised_analysis"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

METHODS = [
    "Original",
    "Uniform brightening",
    "Rolling-ball",
    "Morphological",
    "FSENet",
    "SCARB"
]

SHORT_NAMES = [
    "Original",
    "Uniform",
    "Rolling-ball",
    "Morphological",
    "FSENet",
    "SCARB"
]

COLORS = [
    "#9CA3AF",
    "#F59E0B",
    "#64748B",
    "#16A34A",
    "#9333EA",
    "#2563EB"
]

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.titlesize": 15,
    "axes.labelsize": 12,
    "axes.spines.top": False,
    "axes.spines.right": False
})


# =====================================================
# LOAD CSV
# =====================================================

def read_csv(path):

    with open(
        path,
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        return list(csv.DictReader(file))


summary = read_csv(
    INPUT_DIR / "benchmark_summary.csv"
)

details = read_csv(
    INPUT_DIR / "benchmark_details.csv"
)

comparisons = read_csv(
    INPUT_DIR / "scarb_comparison.csv"
)

summary_lookup = {
    row["method"]: row
    for row in summary
}

assert len(details) == 222

assert set(summary_lookup) == set(METHODS)


# =====================================================
# SAVE FIGURE
# =====================================================

def save_figure(fig, filename):

    fig.tight_layout()

    path = OUTPUT_DIR / filename

    fig.savefig(
        path,
        dpi=300,
        bbox_inches="tight",
        facecolor="white"
    )

    plt.close(fig)

    print("Saved:", filename)


# =====================================================
# GRAPH 1 AND 2: MEAN RMSE AND SSIM
# =====================================================

def plot_mean_metric(
    metric,
    title,
    ylabel,
    filename,
    higher_is_better=False
):

    values = [
        float(summary_lookup[m][metric])
        for m in METHODS
    ]

    fig, ax = plt.subplots(figsize=(10, 6))

    bars = ax.bar(
        SHORT_NAMES,
        values,
        color=COLORS,
        width=0.65
    )

    best_index = (
        np.argmax(values)
        if higher_is_better
        else np.argmin(values)
    )

    bars[best_index].set_edgecolor("#14532D")
    bars[best_index].set_linewidth(2.5)

    ax.set_title(title, fontweight="bold")
    ax.set_ylabel(ylabel)

    ax.set_ylim(
        0,
        1.10 if higher_is_better
        else max(values) * 1.18
    )

    ax.grid(
        axis="y",
        alpha=0.25,
        linestyle="--"
    )

    ax.set_axisbelow(True)

    for bar, value in zip(bars, values):

        label = (
            f"{value:.4f}"
            if higher_is_better
            else f"{value:.2f}"
        )

        ax.annotate(
            label,
            (
                bar.get_x() + bar.get_width() / 2,
                bar.get_height()
            ),
            xytext=(0, 6),
            textcoords="offset points",
            ha="center",
            fontweight="bold"
        )

    ax.tick_params(axis="x", rotation=15)

    save_figure(fig, filename)


plot_mean_metric(
    "mean_rmse",
    "Mean RMSE Comparison (37 Documents)",
    "Mean RMSE (Lower is Better)",
    "benchmark_mean_rmse.png"
)

plot_mean_metric(
    "mean_ssim",
    "Mean SSIM Comparison (37 Documents)",
    "Mean SSIM (Higher is Better)",
    "benchmark_mean_ssim.png",
    higher_is_better=True
)


# =====================================================
# GRAPH 3: PROCESSING TIME
# =====================================================

time_methods = METHODS[1:]
time_names = SHORT_NAMES[1:]

times = [
    float(
        summary_lookup[m][
            "mean_previous_processing_time"
        ]
    )
    for m in time_methods
]

fig, ax = plt.subplots(figsize=(10, 6))

bars = ax.bar(
    time_names,
    times,
    color=COLORS[1:],
    width=0.65
)

ax.set_title(
    "Recorded Mean CPU Processing Time",
    fontweight="bold"
)

ax.set_ylabel("Processing Time (Seconds)")

ax.set_ylim(0, max(times) * 1.2)

ax.grid(axis="y", alpha=0.25)
ax.set_axisbelow(True)

for bar, value in zip(bars, times):

    ax.annotate(
        f"{value:.4f}",
        (
            bar.get_x() + bar.get_width() / 2,
            bar.get_height()
        ),
        xytext=(0, 6),
        textcoords="offset points",
        ha="center",
        fontweight="bold"
    )

ax.set_xlabel(
    "Timings retained from separate experimental runs",
    fontsize=10
)

ax.tick_params(axis="x", rotation=15)

save_figure(
    fig,
    "benchmark_processing_time.png"
)


# =====================================================
# GRAPH 4 AND 5: METRIC DISTRIBUTIONS
# =====================================================

def plot_distribution(
    metric,
    title,
    ylabel,
    filename
):

    values = [
        [
            float(row[metric])
            for row in details
            if row["method"] == method
        ]
        for method in METHODS
    ]

    fig, ax = plt.subplots(figsize=(11, 6))

    boxes = ax.boxplot(
        values,
        patch_artist=True,
        showmeans=True,
        widths=0.6
    )

    ax.set_xticks(
        range(1, len(METHODS) + 1)
    )

    ax.set_xticklabels(SHORT_NAMES)

    for patch, color in zip(
        boxes["boxes"],
        COLORS
    ):

        patch.set_facecolor(color)
        patch.set_alpha(0.65)

    for median in boxes["medians"]:

        median.set_color("black")
        median.set_linewidth(2)

    ax.set_title(title, fontweight="bold")
    ax.set_ylabel(ylabel)

    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)

    ax.tick_params(axis="x", rotation=15)

    save_figure(fig, filename)


plot_distribution(
    "rmse",
    "RMSE Distribution Across 37 Documents",
    "RMSE (Lower is Better)",
    "benchmark_rmse_distribution.png"
)

plot_distribution(
    "ssim",
    "SSIM Distribution Across 37 Documents",
    "SSIM (Higher is Better)",
    "benchmark_ssim_distribution.png"
)


# =====================================================
# GRAPH 6: SCARB RELATIVE RMSE IMPROVEMENT
# =====================================================

baseline_names = [
    row["baseline"]
    for row in comparisons
]

improvements = [
    float(row["rmse_improvement_percent"])
    for row in comparisons
]

improvement_colors = [
    "#16A34A" if value >= 0
    else "#DC2626"
    for value in improvements
]

fig, ax = plt.subplots(figsize=(10, 6))

bars = ax.barh(
    baseline_names,
    improvements,
    color=improvement_colors
)

ax.axvline(0, color="black", linewidth=1)

ax.set_title(
    "SCARB Relative RMSE Improvement",
    fontweight="bold"
)

ax.set_xlabel(
    "Relative Reduction in Mean RMSE (%)"
)

ax.set_xlim(
    min(-30, min(improvements) - 12),
    max(improvements) + 15
)

ax.invert_yaxis()

ax.grid(axis="x", alpha=0.25)
ax.set_axisbelow(True)

for bar, value in zip(bars, improvements):

    ax.text(
        value + (2 if value >= 0 else -2),
        bar.get_y() + bar.get_height() / 2,
        f"{value:+.2f}%",
        va="center",
        ha="left" if value >= 0 else "right",
        fontweight="bold"
    )

save_figure(
    fig,
    "scarb_relative_rmse_improvement.png"
)


# =====================================================
# GRAPH 7: PAIRED DOCUMENT COMPARISON
# =====================================================

fig, axes = plt.subplots(
    1,
    2,
    figsize=(14, 6),
    sharey=True
)

for ax, metric in zip(
    axes,
    ["rmse", "ssim"]
):

    improved = np.array([
        int(row[f"{metric}_improved"])
        for row in comparisons
    ])

    unchanged = np.array([
        int(row[f"{metric}_unchanged"])
        for row in comparisons
    ])

    worse = np.array([
        int(row[f"{metric}_worse"])
        for row in comparisons
    ])

    ax.barh(
        baseline_names,
        improved,
        color="#16A34A",
        label="Improved"
    )

    ax.barh(
        baseline_names,
        unchanged,
        left=improved,
        color="#9CA3AF",
        label="Unchanged"
    )

    ax.barh(
        baseline_names,
        worse,
        left=improved + unchanged,
        color="#DC2626",
        label="Worse"
    )

    for i in range(len(baseline_names)):

        segments = [
            (0, improved[i]),
            (improved[i], unchanged[i]),
            (
                improved[i] + unchanged[i],
                worse[i]
            )
        ]

        for start, count in segments:

            if count > 0:

                ax.text(
                    start + count / 2,
                    i,
                    str(count),
                    ha="center",
                    va="center",
                    color="white",
                    fontweight="bold",
                    fontsize=9
                )

    ax.set_title(
        metric.upper() + " Comparison",
        fontweight="bold"
    )

    ax.set_xlabel("Number of Documents")
    ax.set_xlim(0, 37)

    ax.grid(axis="x", alpha=0.2)
    ax.set_axisbelow(True)

axes[0].invert_yaxis()

axes[1].legend(
    loc="lower center",
    bbox_to_anchor=(0.5, -0.23),
    ncol=3
)

fig.suptitle(
    "SCARB Paired Performance Against Baselines",
    fontsize=16,
    fontweight="bold"
)

save_figure(
    fig,
    "scarb_paired_comparison.png"
)


# =====================================================
# FINAL MESSAGE
# =====================================================

print("\n" + "=" * 65)
print("STANDARDISED BENCHMARK ANALYSIS COMPLETED")
print("=" * 65)

print("Documents: 37")
print("Methods: 6")
print("Total evaluations: 222")
print("Graphs generated: 7")
print("Resolution: 300 DPI")

print("\nOutput folder:")
print(OUTPUT_DIR)

print("=" * 65)
