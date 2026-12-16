from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

PROJECT = Path(__file__).resolve().parent

INPUT_FOLDER = PROJECT / "roi_evaluation"
OUTPUT_FOLDER = PROJECT / "roi_analysis"

METHODS = [
    "Original",
    "Uniform",
    "Rolling-ball",
    "Morphological",
    "SCARB"
]

COLORS = [
    "#9CA3AF",
    "#E5A33F",
    "#4A82B8",
    "#4B9D77",
    "#8054B3"
]


def save_figure(fig, filename):

    path = OUTPUT_FOLDER / filename

    fig.tight_layout()

    fig.savefig(
        path,
        dpi=300,
        bbox_inches="tight",
        facecolor="white"
    )

    plt.close(fig)

    print(f"Created: {filename}")


def plot_overall(summary, metric, ylabel,
                 title, filename):

    values = summary[metric].values

    fig, ax = plt.subplots(
        figsize=(10, 6)
    )

    bars = ax.bar(
        METHODS,
        values,
        color=COLORS,
        width=0.65
    )

    decimals = 4 if metric == "mean_ssim" else 2

    ax.bar_label(
        bars,
        fmt=f"%.{decimals}f",
        padding=5,
        fontsize=10
    )

    ax.set_title(
        title,
        fontsize=15,
        fontweight="bold",
        pad=20
    )

    ax.set_ylabel(ylabel, fontsize=12)

    if metric == "mean_ssim":

        ax.set_ylim(0, 1.08)

    else:

        ax.set_ylim(
            0,
            max(values) * 1.18
        )

    ax.grid(
        axis="y",
        linestyle="--",
        alpha=0.3
    )

    ax.set_axisbelow(True)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    save_figure(fig, filename)


def plot_categories(category, metric,
                    ylabel, title, filename):

    categories = [
        "photograph",
        "pie_chart",
        "shaded_box"
    ]

    labels = [
        "Photographs\n(6 ROIs)",
        "Pie Chart\n(1 ROI)",
        "Shaded Boxes\n(4 ROIs)"
    ]

    pivot = category.pivot(
        index="graphics_type",
        columns="method",
        values=metric
    )

    pivot = pivot.reindex(categories)

    x = np.arange(len(categories))
    width = 0.15

    fig, ax = plt.subplots(
        figsize=(13, 7)
    )

    for index, method in enumerate(METHODS):

        values = pivot[method].values

        bars = ax.bar(
            x + (index - 2) * width,
            values,
            width,
            label=method,
            color=COLORS[index]
        )

        decimals = (
            3 if metric == "mean_ssim"
            else 2
        )

        ax.bar_label(
            bars,
            fmt=f"%.{decimals}f",
            padding=3,
            fontsize=8
        )

    ax.set_xticks(x)
    ax.set_xticklabels(labels)

    ax.set_ylabel(ylabel, fontsize=12)

    ax.set_title(
        title,
        fontsize=15,
        fontweight="bold",
        pad=20
    )

    if metric == "mean_ssim":

        ax.set_ylim(0, 1.12)

    else:

        ax.set_ylim(
            0,
            pivot[METHODS].max().max() * 1.2
        )

    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.13),
        ncol=5,
        frameon=False
    )

    ax.grid(
        axis="y",
        linestyle="--",
        alpha=0.3
    )

    ax.set_axisbelow(True)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    save_figure(fig, filename)


def plot_individual_regions(details):

    pivot = details.pivot(
        index=["filename", "roi_id"],
        columns="method",
        values="rmse"
    )

    pivot = pivot.sort_index()

    labels = [
        f"{filename.replace('.png', '')}\nROI {roi_id}"
        for filename, roi_id in pivot.index
    ]

    x = np.arange(len(labels))
    width = 0.24

    fig, ax = plt.subplots(
        figsize=(15, 7)
    )

    selected_methods = [
        "Rolling-ball",
        "Morphological",
        "SCARB"
    ]

    selected_colors = [
        COLORS[2],
        COLORS[3],
        COLORS[4]
    ]

    for index, method in enumerate(
        selected_methods
    ):

        ax.bar(
            x + (index - 1) * width,
            pivot[method].values,
            width,
            label=method,
            color=selected_colors[index]
        )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)

    ax.set_ylabel("RMSE", fontsize=12)

    ax.set_title(
        "Restoration Performance Across "
        "Individual Graphical Regions",
        fontsize=15,
        fontweight="bold",
        pad=20
    )

    ax.legend(
        loc="upper right",
        frameon=False
    )

    ax.grid(
        axis="y",
        linestyle="--",
        alpha=0.3
    )

    ax.set_axisbelow(True)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    save_figure(
        fig,
        "roi_individual_rmse.png"
    )


def main():

    OUTPUT_FOLDER.mkdir(exist_ok=True)

    summary = pd.read_csv(
        INPUT_FOLDER / "roi_content_summary.csv"
    )

    summary = (
        summary.set_index("method")
        .reindex(METHODS)
        .reset_index()
    )

    category = pd.read_csv(
        INPUT_FOLDER / "roi_category_summary.csv"
    )

    details = pd.read_csv(
        INPUT_FOLDER / "roi_details.csv"
    )

    print("GRAPHICAL ROI ANALYSIS\n")

    plot_overall(
        summary,
        "mean_rmse",
        "Mean RMSE (Lower is Better)",
        "Graphical ROI Restoration: Mean RMSE",
        "roi_mean_rmse.png"
    )

    plot_overall(
        summary,
        "mean_ssim",
        "Mean SSIM (Higher is Better)",
        "Graphical ROI Restoration: Mean SSIM",
        "roi_mean_ssim.png"
    )

    plot_categories(
        category,
        "mean_rmse",
        "Mean RMSE (Lower is Better)",
        "Restoration Performance by "
        "Graphical Content Type",
        "roi_category_rmse.png"
    )

    plot_categories(
        category,
        "mean_ssim",
        "Mean SSIM (Higher is Better)",
        "Structural Preservation by "
        "Graphical Content Type",
        "roi_category_ssim.png"
    )

    plot_individual_regions(details)

    # Compare SCARB against rolling-ball
    pivot = details.pivot(
        index=["filename", "roi_id"],
        columns="method",
        values="rmse"
    )

    difference = (
        pivot["Rolling-ball"] - pivot["SCARB"]
    )

    tolerance = 0.0001

    improved = int(
        (difference > tolerance).sum()
    )

    unchanged = int(
        (difference.abs() <= tolerance).sum()
    )

    worse = int(
        (difference < -tolerance).sum()
    )

    print("\nSCARB VS ROLLING-BALL")

    print(f"Improved ROIs: {improved}")
    print(f"Unchanged ROIs: {unchanged}")
    print(f"Worse ROIs: {worse}")

    print(f"\nOutput folder: {OUTPUT_FOLDER}")

    print(
        "\nGraphical ROI analysis "
        "completed successfully."
    )


if __name__ == "__main__":
    main()