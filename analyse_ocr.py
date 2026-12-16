import csv
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt


METHODS = [
    ("original", "Original"),
    ("uniform", "Uniform brightening"),
    ("rolling", "Rolling-ball R10"),
    ("morphological", "Morphological K11"),
    ("selective", "Proposed SCARB")
]

COLORS = [
    "#999999",
    "#E4A648",
    "#4B82B8",
    "#50A478",
    "#8057B5"
]


def main():

    project = Path(__file__).resolve().parent

    input_path = (
        project / "ocr_results" / "ocr_details.csv"
    )

    output_folder = project / "ocr_analysis"
    output_folder.mkdir(exist_ok=True)

    with input_path.open(
            encoding="utf-8-sig"
    ) as file:

        rows = list(csv.DictReader(file))

    filenames = sorted({
        row["filename"] for row in rows
    })

    labels = []
    mean_values = []
    method_values = {}

    print("OCR PERFORMANCE ANALYSIS")
    print(f"Documents: {len(filenames)}")

    for method, label in METHODS:

        values = [
            float(row["cer_percent"])
            for row in rows
            if row["method"] == method
        ]

        mean_cer = np.mean(values)

        labels.append(label)
        mean_values.append(mean_cer)

        method_values[method] = {
            row["filename"]: float(
                row["cer_percent"]
            )
            for row in rows
            if row["method"] == method
        }

        print(
            f"{label:<28}"
            f"{mean_cer:>7.2f}%"
        )

    # Graph 1: Overall mean CER

    fig, ax = plt.subplots(figsize=(12, 6))

    bars = ax.bar(
        labels,
        mean_values,
        color=COLORS,
        width=0.65
    )

    ax.bar_label(
        bars,
        fmt="%.2f%%",
        padding=5,
        fontsize=11
    )

    ax.set_title(
        "Mean Character Error Rate Comparison",
        fontsize=16
    )

    ax.set_ylabel("Mean CER (%)")

    ax.set_ylim(
        0,
        max(mean_values) * 1.15
    )

    ax.grid(
        axis="y",
        alpha=0.25
    )

    ax.set_axisbelow(True)

    plt.xticks(rotation=15, ha="right")

    plt.tight_layout()

    figure1 = (
        output_folder
        / "ocr_mean_cer_comparison.png"
    )

    plt.savefig(
        figure1,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(f"\nFigure saved: {figure1}")

    # Graph 2: CER for each document

    fig, ax = plt.subplots(figsize=(15, 7))

    x = np.arange(len(filenames))
    width = 0.15

    for index, (method, label) in enumerate(
            METHODS
    ):

        values = [
            method_values[method][filename]
            for filename in filenames
        ]

        ax.bar(
            x + (index - 2) * width,
            values,
            width,
            label=label,
            color=COLORS[index]
        )

    ax.set_title(
        "OCR Performance Across Individual Documents",
        fontsize=16
    )

    ax.set_xlabel("Document ID")

    ax.set_ylabel("CER (%)")

    ax.set_xticks(x)

    ax.set_xticklabels([
        Path(filename).stem
        for filename in filenames
    ])

    ax.grid(
        axis="y",
        alpha=0.25
    )

    ax.set_axisbelow(True)

    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.12),
        ncol=3
    )

    plt.tight_layout()

    figure2 = (
        output_folder
        / "ocr_document_cer_comparison.png"
    )

    plt.savefig(
        figure2,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(f"Figure saved: {figure2}")

    # Relative CER reduction

    scarb = mean_values[4]

    print("\nSCARB CER COMPARISON")

    for index in [0, 1, 2, 3]:

        reduction = (
            (mean_values[index] - scarb)
            / mean_values[index]
        ) * 100

        print(
            f"Compared with {labels[index]}: "
            f"{reduction:+.2f}%"
        )

    print("\nOCR analysis completed successfully.")


if __name__ == "__main__":
    main()