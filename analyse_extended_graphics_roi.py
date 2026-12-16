
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# =====================================================
# CONFIGURATION
# =====================================================

PROJECT = Path(__file__).resolve().parent

INPUT_FOLDER = PROJECT / "extended_roi_evaluation"

OUTPUT_FOLDER = PROJECT / "extended_roi_analysis"

OUTPUT_FOLDER.mkdir(
    parents=True,
    exist_ok=True
)

METHODS = [
    "Original",
    "Uniform",
    "Rolling-ball",
    "Morphological",
    "FSENet",
    "SCARB"
]

COLORS = {
    "Original": "#9CA3AF",
    "Uniform": "#F59E0B",
    "Rolling-ball": "#64748B",
    "Morphological": "#16A34A",
    "FSENet": "#9333EA",
    "SCARB": "#2563EB"
}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 12,
    "axes.titlesize": 17,
    "axes.titleweight": "bold",
    "axes.labelsize": 13,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.spines.top": False,
    "axes.spines.right": False
})


# =====================================================
# LOAD RESULTS
# =====================================================

content = pd.read_csv(
    INPUT_FOLDER / "roi_content_summary.csv"
)

regions = pd.read_csv(
    INPUT_FOLDER / "roi_summary.csv"
)

categories = pd.read_csv(
    INPUT_FOLDER / "roi_category_summary.csv"
)

details = pd.read_csv(
    INPUT_FOLDER / "roi_details.csv"
)

comparison = pd.read_csv(
    INPUT_FOLDER / "scarb_content_comparison.csv"
)

content = (
    content.set_index("method")
    .loc[METHODS]
    .reset_index()
)

regions = (
    regions.set_index("method")
    .loc[METHODS]
    .reset_index()
)

if len(details) != 66:
    raise ValueError(
        "Expected 66 ROI evaluations."
    )

if details["filename"].nunique() != 7:
    raise ValueError(
        "Expected seven documents."
    )

if details["content_group"].nunique() != 6:
    raise ValueError(
        "Expected six known content groups."
    )


# =====================================================
# SAVE FIGURE
# =====================================================

def save_figure(fig, filename):

    fig.tight_layout()

    fig.savefig(
        OUTPUT_FOLDER / filename,
        dpi=300,
        bbox_inches="tight",
        facecolor="white"
    )

    plt.close(fig)

    print("Saved:", filename)


# =====================================================
# STANDARD BAR CHART
# =====================================================

def plot_summary(
    data,
    metric,
    title,
    ylabel,
    filename
):

    fig, ax = plt.subplots(
        figsize=(12, 6.5)
    )

    values = data[metric].to_numpy()

    bars = ax.bar(
        data["method"],
        values,
        color=[
            COLORS[m]
            for m in data["method"]
        ],
        width=0.65
    )

    best = (
        np.argmin(values)
        if metric == "mean_rmse"
        else np.argmax(values)
    )

    bars[best].set_edgecolor("#14532D")
    bars[best].set_linewidth(2.5)

    for bar, value in zip(bars, values):

        label = (
            f"{value:.2f}"
            if metric == "mean_rmse"
            else f"{value:.4f}"
        )

        ax.annotate(
            label,
            (
                bar.get_x()
                + bar.get_width() / 2,
                value
            ),
            xytext=(0, 6),
            textcoords="offset points",
            ha="center",
            fontweight="bold"
        )

    ax.set_title(title, pad=20)
    ax.set_ylabel(ylabel)

    ax.set_ylim(
        0,
        max(values) * 1.18
        if metric == "mean_rmse"
        else 1.08
    )

    ax.grid(
        axis="y",
        linestyle="--",
        alpha=0.25
    )

    ax.set_axisbelow(True)

    plt.setp(
        ax.get_xticklabels(),
        rotation=15,
        ha="right"
    )

    save_figure(fig, filename)


# =====================================================
# GRAPH 1: CONTENT-GROUP RMSE
# =====================================================

plot_summary(
    content,
    "mean_rmse",
    "Graphical Content-Group Mean RMSE",
    "Mean RMSE (Lower is Better)",
    "extended_roi_content_rmse.png"
)


# =====================================================
# GRAPH 2: CONTENT-GROUP SSIM
# =====================================================

plot_summary(
    content,
    "mean_ssim",
    "Graphical Content-Group Mean SSIM",
    "Mean SSIM (Higher is Better)",
    "extended_roi_content_ssim.png"
)


# =====================================================
# GRAPH 3: INDIVIDUAL ROI RMSE
# =====================================================

plot_summary(
    regions,
    "mean_rmse",
    "Mean RMSE Across 11 Graphical Regions",
    "Mean RMSE (Lower is Better)",
    "extended_roi_region_rmse.png"
)


# =====================================================
# CATEGORY COMPARISON FUNCTION
# =====================================================

def plot_categories(metric, filename):

    category_order = [
        "photograph",
        "pie_chart",
        "shaded_box"
    ]

    category_labels = [
        "Photographs\n(n=6)",
        "Pie Chart\n(n=1)",
        "Shaded Boxes\n(n=4)"
    ]

    pivot = categories.pivot(
        index="graphics_type",
        columns="method",
        values=metric
    ).loc[category_order, METHODS]

    x = np.arange(len(category_order))
    width = 0.13

    fig, ax = plt.subplots(
        figsize=(14, 7)
    )

    for i, method in enumerate(METHODS):

        values = pivot[method].to_numpy()

        bars = ax.bar(
            x + (i - 2.5) * width,
            values,
            width,
            color=COLORS[method],
            label=method
        )

        for bar, value in zip(bars, values):

            label = (
                f"{value:.1f}"
                if metric == "mean_rmse"
                else f"{value:.3f}"
            )

            ax.annotate(
                label,
                (
                    bar.get_x()
                    + bar.get_width() / 2,
                    value
                ),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                fontsize=8,
                rotation=90
            )

    ax.set_xticks(x)
    ax.set_xticklabels(category_labels)

    if metric == "mean_rmse":

        ax.set_title(
            "Graphical RMSE by Content Type",
            pad=20
        )

        ax.set_ylabel(
            "Mean RMSE (Lower is Better)"
        )

        ax.set_ylim(
            0,
            pivot.to_numpy().max() * 1.25
        )

    else:

        ax.set_title(
            "Graphical SSIM by Content Type",
            pad=20
        )

        ax.set_ylabel(
            "Mean SSIM (Higher is Better)"
        )

        ax.set_ylim(0, 1.15)

    ax.grid(
        axis="y",
        linestyle="--",
        alpha=0.25
    )

    ax.set_axisbelow(True)

    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.12),
        ncol=6,
        frameon=False
    )

    save_figure(fig, filename)


# =====================================================
# GRAPH 4: CATEGORY RMSE
# =====================================================

plot_categories(
    "mean_rmse",
    "extended_roi_category_rmse.png"
)


# =====================================================
# GRAPH 5: CATEGORY SSIM
# =====================================================

plot_categories(
    "mean_ssim",
    "extended_roi_category_ssim.png"
)


# =====================================================
# GRAPH 6: SCARB VS FSENET PER ROI
# =====================================================

selected = details[
    details["method"].isin(
        ["FSENet", "SCARB"]
    )
]

pivot = selected.pivot(
    index=["filename", "roi_id"],
    columns="method",
    values="rmse"
).sort_index()

labels = [
    f"{Path(filename).stem}\nROI {roi_id}"
    for filename, roi_id in pivot.index
]

x = np.arange(len(labels))
width = 0.36

fig, ax = plt.subplots(
    figsize=(15, 7)
)

ax.bar(
    x - width / 2,
    pivot["FSENet"],
    width,
    label="FSENet",
    color=COLORS["FSENet"]
)

ax.bar(
    x + width / 2,
    pivot["SCARB"],
    width,
    label="SCARB",
    color=COLORS["SCARB"]
)

ax.set_xticks(x)
ax.set_xticklabels(labels)

ax.set_title(
    "SCARB vs FSENet Across Individual Graphical Regions",
    pad=20
)

ax.set_ylabel(
    "RMSE (Lower is Better)"
)

ax.grid(
    axis="y",
    linestyle="--",
    alpha=0.25
)

ax.set_axisbelow(True)
ax.legend(frameon=False)

save_figure(
    fig,
    "extended_roi_scarb_vs_fsenet.png"
)


# =====================================================
# GRAPH 7: RELATIVE RMSE IMPROVEMENT
# =====================================================

comparison = (
    comparison.set_index("baseline")
    .loc[METHODS[:-1]]
    .reset_index()
)

values = comparison[
    "rmse_improvement_percent"
].to_numpy()

fig, ax = plt.subplots(
    figsize=(12, 6.5)
)

bars = ax.barh(
    comparison["baseline"],
    values,
    color=[
        "#16A34A" if v >= 0
        else "#DC2626"
        for v in values
    ],
    height=0.65
)

ax.axvline(
    0,
    color="black",
    linewidth=1.2
)

for bar, value in zip(bars, values):

    ax.annotate(
        f"{value:+.2f}%",
        (
            value,
            bar.get_y()
            + bar.get_height() / 2
        ),
        xytext=(
            8 if value >= 0 else -8,
            0
        ),
        textcoords="offset points",
        va="center",
        ha=(
            "left" if value >= 0
            else "right"
        ),
        fontweight="bold"
    )

ax.set_xlim(
    min(-20, min(values) - 15),
    max(values) + 15
)

ax.invert_yaxis()

ax.set_title(
    "SCARB Relative Graphical RMSE Improvement",
    pad=20
)

ax.set_xlabel(
    "Relative Reduction in Mean RMSE (%)"
)

ax.grid(
    axis="x",
    linestyle="--",
    alpha=0.25
)

ax.set_axisbelow(True)

save_figure(
    fig,
    "extended_roi_relative_improvement.png"
)


# =====================================================
# FINAL SUMMARY
# =====================================================

print("\n" + "=" * 65)
print("EXTENDED GRAPHICAL ROI ANALYSIS COMPLETED")
print("=" * 65)

print("Documents:", details["filename"].nunique())
print("Known content groups:", 6)
print("Graphical regions:", 11)
print("Methods:", len(METHODS))
print("Total evaluations:", len(details))
print("Graphs generated:", 7)
print("Resolution: 300 DPI")

print("\nOutput folder:")
print(OUTPUT_FOLDER)

print("=" * 65)
