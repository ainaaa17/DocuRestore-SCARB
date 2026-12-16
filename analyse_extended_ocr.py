
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


PROJECT = Path(__file__).resolve().parent

INPUT_FOLDER = PROJECT / "extended_ocr_results"

OUTPUT_FOLDER = PROJECT / "extended_ocr_analysis"

OUTPUT_FOLDER.mkdir(exist_ok=True)


METHOD_KEYS = [
    "original",
    "uniform",
    "rolling",
    "morphological",
    "fsenet",
    "selective"
]

METHOD_NAMES = [
    "Original",
    "Uniform",
    "Rolling-ball",
    "Morphological",
    "FSENet",
    "SCARB"
]

SUMMARY_NAMES = [
    "Original",
    "Uniform brightening",
    "Rolling-ball R10",
    "Morphological K11",
    "FSENet",
    "Proposed SCARB"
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
    "font.size": 12,
    "axes.titlesize": 18,
    "axes.titleweight": "bold",
    "axes.labelsize": 13,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.spines.top": False,
    "axes.spines.right": False
})


def save_graph(fig, filename):

    path = OUTPUT_FOLDER / filename

    fig.savefig(
        path,
        dpi=300,
        bbox_inches="tight",
        facecolor="white"
    )

    plt.close(fig)

    print(f"Saved: {filename}")


def style_axis(ax):

    ax.grid(
        axis="y",
        linestyle="--",
        alpha=0.3
    )

    ax.set_axisbelow(True)


def add_bar_labels(ax, bars):

    for bar in bars:

        value = bar.get_height()

        ax.annotate(
            f"{value:.2f}%",
            (
                bar.get_x() + bar.get_width() / 2,
                value
            ),
            xytext=(0, 5),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=11,
            fontweight="bold"
        )


def plot_cer_summary(
    values,
    title,
    ylabel,
    filename
):

    fig, ax = plt.subplots(
        figsize=(12, 7)
    )

    bars = ax.bar(
        METHOD_NAMES,
        values,
        color=COLORS,
        width=0.65
    )

    best_index = np.argmin(values)

    bars[best_index].set_edgecolor("#14532D")
    bars[best_index].set_linewidth(2.5)

    add_bar_labels(ax, bars)

    ax.set_title(title, pad=20)
    ax.set_ylabel(ylabel)

    ax.set_ylim(
        0,
        max(values) * 1.20
    )

    plt.setp(
        ax.get_xticklabels(),
        rotation=15,
        ha="right"
    )

    style_axis(ax)

    save_graph(fig, filename)


def main():

    details = pd.read_csv(
        INPUT_FOLDER / "extended_ocr_details.csv"
    )

    summary = pd.read_csv(
        INPUT_FOLDER / "extended_ocr_summary.csv"
    )

    # Verify experiment completeness

    assert details["filename"].nunique() == 8

    assert details["method"].nunique() == 6

    assert len(details) == 48

    assert not details.duplicated(
        ["filename", "method"]
    ).any()

    assert set(details["method"]) == set(
        METHOD_KEYS
    )

    assert details.groupby(
        "filename"
    )["method"].nunique().eq(6).all()

    assert details["cer_percent"].notna().all()

    summary = summary.set_index(
        "method"
    ).loc[SUMMARY_NAMES]

    mean_values = summary[
        "mean_cer_percent"
    ].to_numpy()

    weighted_values = summary[
        "weighted_cer_percent"
    ].to_numpy()

    # Graph 1: Mean CER

    plot_cer_summary(
        mean_values,
        "Mean OCR Character Error Rate (8 Documents)",
        "Mean CER (%) — Lower is Better",
        "extended_ocr_mean_cer.png"
    )

    # Graph 2: Weighted CER

    plot_cer_summary(
        weighted_values,
        "Weighted OCR Character Error Rate",
        "Weighted CER (%) — Lower is Better",
        "extended_ocr_weighted_cer.png"
    )

    # Prepare per-document results

    pivot = details.pivot(
        index="filename",
        columns="method",
        values="cer_percent"
    )

    pivot = pivot[METHOD_KEYS]

    document_names = [
        Path(name).stem
        for name in pivot.index
    ]

    x = np.arange(len(document_names))

    # Graph 3: Individual document comparison

    fig, ax = plt.subplots(
        figsize=(17, 8)
    )

    width = 0.13

    for index, method in enumerate(METHOD_KEYS):

        offset = (
            index - (len(METHOD_KEYS) - 1) / 2
        ) * width

        ax.bar(
            x + offset,
            pivot[method],
            width,
            color=COLORS[index],
            label=METHOD_NAMES[index]
        )

    ax.set_title(
        "OCR Error Rate Across Individual Documents",
        pad=20
    )

    ax.set_ylabel(
        "CER (%) — Lower is Better"
    )

    ax.set_xlabel("Document ID")

    ax.set_xticks(x)
    ax.set_xticklabels(document_names)

    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.12),
        ncol=6,
        frameon=False
    )

    style_axis(ax)

    save_graph(
        fig,
        "extended_ocr_document_comparison.png"
    )

    # Graph 4: SCARB versus FSENet

    fig, ax = plt.subplots(
        figsize=(14, 7)
    )

    width = 0.35

    fsenet_bars = ax.bar(
        x - width / 2,
        pivot["fsenet"],
        width,
        label="FSENet",
        color="#9333EA"
    )

    scarb_bars = ax.bar(
        x + width / 2,
        pivot["selective"],
        width,
        label="SCARB",
        color="#2563EB"
    )

    add_bar_labels(ax, fsenet_bars)
    add_bar_labels(ax, scarb_bars)

    ax.set_title(
        "SCARB vs FSENet: OCR Performance",
        pad=20
    )

    ax.set_ylabel(
        "CER (%) — Lower is Better"
    )

    ax.set_xlabel("Document ID")

    ax.set_xticks(x)
    ax.set_xticklabels(document_names)

    ax.set_ylim(
        0,
        max(
            pivot["fsenet"].max(),
            pivot["selective"].max()
        ) * 1.20
    )

    ax.legend(frameon=False)

    style_axis(ax)

    save_graph(
        fig,
        "extended_ocr_scarb_vs_fsenet.png"
    )

    # Graph 5: Relative CER improvement

    scarb_mean = mean_values[-1]

    improvements = (
        (mean_values[:-1] - scarb_mean)
        / mean_values[:-1]
    ) * 100

    improvement_colors = [
        "#16A34A" if value >= 0 else "#DC2626"
        for value in improvements
    ]

    fig, ax = plt.subplots(
        figsize=(12, 7)
    )

    bars = ax.barh(
        METHOD_NAMES[:-1],
        improvements,
        color=improvement_colors
    )

    ax.axvline(
        0,
        color="black",
        linewidth=1.3
    )

    for bar, value in zip(bars, improvements):

        offset = 1.5 if value >= 0 else -1.5

        ax.text(
            value + offset,
            bar.get_y() + bar.get_height() / 2,
            f"{value:+.2f}%",
            va="center",
            ha="left" if value >= 0 else "right",
            fontweight="bold"
        )

    ax.set_xlim(
        min(-15, min(improvements) - 15),
        max(improvements) + 15
    )

    ax.invert_yaxis()

    ax.set_title(
        "SCARB Relative CER Improvement",
        pad=20
    )

    ax.set_xlabel(
        "Relative Reduction in Mean CER (%)"
    )

    ax.grid(
        axis="x",
        linestyle="--",
        alpha=0.3
    )

    ax.set_axisbelow(True)

    save_graph(
        fig,
        "extended_ocr_relative_improvement.png"
    )

    # Graph 6: Paired performance

    paired_rows = []

    tolerance = 1e-9

    for method, name in zip(
        METHOD_KEYS[:-1],
        METHOD_NAMES[:-1]
    ):

        difference = (
            pivot[method] - pivot["selective"]
        )

        improved = int(
            (difference > tolerance).sum()
        )

        unchanged = int(
            (difference.abs() <= tolerance).sum()
        )

        worse = int(
            (difference < -tolerance).sum()
        )

        paired_rows.append({
            "baseline": name,
            "improved": improved,
            "unchanged": unchanged,
            "worse": worse
        })

    paired = pd.DataFrame(paired_rows)

    paired.to_csv(
        OUTPUT_FOLDER / "ocr_paired_comparison.csv",
        index=False
    )

    fig, ax = plt.subplots(
        figsize=(12, 7)
    )

    left = np.zeros(len(paired))

    categories = [
        ("improved", "Improved", "#16A34A"),
        ("unchanged", "Unchanged", "#9CA3AF"),
        ("worse", "Worse", "#DC2626")
    ]

    for column, label, color in categories:

        values = paired[column].to_numpy()

        bars = ax.barh(
            paired["baseline"],
            values,
            left=left,
            color=color,
            label=label
        )

        for bar, value in zip(bars, values):

            if value > 0:

                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_y() + bar.get_height() / 2,
                    str(value),
                    ha="center",
                    va="center",
                    color="white",
                    fontweight="bold"
                )

        left += values

    ax.invert_yaxis()

    ax.set_xlim(0, 8)
    ax.set_xticks(range(9))

    ax.set_title(
        "SCARB Paired OCR Performance Against Baselines",
        pad=20
    )

    ax.set_xlabel("Number of Documents")

    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.10),
        ncol=3,
        frameon=False
    )

    save_graph(
        fig,
        "extended_ocr_paired_comparison.png"
    )

    # Save relative improvement results

    improvement_table = pd.DataFrame({
        "baseline": METHOD_NAMES[:-1],
        "baseline_mean_cer": mean_values[:-1],
        "scarb_mean_cer": scarb_mean,
        "relative_improvement_percent": improvements
    })

    improvement_table.to_csv(
        OUTPUT_FOLDER / "ocr_relative_improvement.csv",
        index=False
    )

    print("\n" + "=" * 65)
    print("SCARB PAIRED OCR PERFORMANCE")
    print("=" * 65)

    print(paired.to_string(index=False))

    print("\n" + "=" * 65)
    print("EXTENDED OCR ANALYSIS COMPLETED")
    print("=" * 65)

    print("Documents: 8")
    print("Methods: 6")
    print("Total evaluations: 48")
    print("Graphs generated: 6")
    print("Resolution: 300 DPI")

    print("\nOutput folder:")
    print(OUTPUT_FOLDER)

    print("=" * 65)


if __name__ == "__main__":
    main()
