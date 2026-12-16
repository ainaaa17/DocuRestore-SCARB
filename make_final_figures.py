
import csv
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from PIL import Image, ImageEnhance

from selective_content_aware import (
    correct_shadow,
    detect_graphics,
    selective_correction,
    measure_quality
)


# ==========================================
# 1. Fixed algorithm parameters
# ==========================================

RADIUS = 10
MINIMUM_THICKNESS = 30
PROTECTION_STRENGTH = 0.50
BRIGHTNESS_FACTOR = 1.10

ROOT = Path(__file__).resolve().parent

DATA_FOLDER = ROOT / "data" / "final_test"

OUTPUT_FOLDER = ROOT / "final_report_figures"

OUTPUT_FOLDER.mkdir(exist_ok=True)


# ==========================================
# 2. Generate image comparison
# ==========================================

def create_comparison(filename, category):

    with Image.open(
        DATA_FOLDER / "img" / filename
    ) as source:
        page = source.convert("L")

    original = np.asarray(
        page, dtype=np.float32
    )

    with Image.open(
        DATA_FOLDER / "gt" / filename
    ) as source:
        reference = np.asarray(
            source.convert("L"),
            dtype=np.float64
        )

    uniform = np.asarray(
        ImageEnhance.Brightness(page).enhance(
            BRIGHTNESS_FACTOR
        ),
        dtype=np.float32
    )

    rolling = correct_shadow(
        original, radius=RADIUS
    )

    graphics_mask = detect_graphics(
        original, MINIMUM_THICKNESS
    )

    selective = selective_correction(
        original,
        rolling,
        graphics_mask,
        PROTECTION_STRENGTH
    )

    coverage = np.mean(graphics_mask) * 100

    images = [
        original,
        uniform,
        rolling,
        graphics_mask,
        selective,
        reference
    ]

    names = [
        "Original Shadow Image",
        "Uniform Brightening",
        "Standard Rolling-Ball",
        "Detected Graphics Mask",
        "Proposed SCARB",
        "Ground Truth"
    ]

    fig, axes = plt.subplots(
        2, 3,
        figsize=(15, 11),
        layout="constrained"
    )

    for i, ax in enumerate(axes.flat):

        image = images[i]

        if i == 3:

            ax.imshow(
                image,
                cmap="gray",
                vmin=0,
                vmax=1
            )

            title = (
                f"{names[i]}\n"
                f"Coverage: {coverage:.2f}%"
            )

        else:

            ax.imshow(
                image,
                cmap="gray",
                vmin=0,
                vmax=255
            )

            if i == 5:
                title = names[i]

            else:

                rmse, ssim = measure_quality(
                    image, reference
                )

                title = (
                    f"{names[i]}\n"
                    f"RMSE: {rmse:.2f} | "
                    f"SSIM: {ssim:.4f}"
                )

        ax.set_title(
            title,
            fontsize=11,
            fontweight="bold",
            pad=10
        )

        ax.axis("off")

    fig.suptitle(
        f"{category} — {filename}",
        fontsize=17,
        fontweight="bold"
    )

    output_name = (
        f"{category.lower().replace(' ', '_')}_"
        f"{Path(filename).stem}.png"
    )

    output_path = OUTPUT_FOLDER / output_name

    fig.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight",
        facecolor="white"
    )

    plt.close(fig)

    print(f"Saved: {output_name}")


# ==========================================
# 3. Load final evaluation results
# ==========================================

def load_results():

    with open(
        ROOT / "final_test_summary.csv",
        newline="",
        encoding="utf-8"
    ) as file:

        summary = list(csv.DictReader(file))

    with open(
        ROOT / "final_test_details.csv",
        newline="",
        encoding="utf-8"
    ) as file:

        details = list(csv.DictReader(file))

    return summary, details


# ==========================================
# 4. Create performance charts
# ==========================================

def create_metric_chart(
        names,
        values,
        ylabel,
        title,
        filename,
        decimals
):

    fig, ax = plt.subplots(
        figsize=(10, 6),
        layout="constrained"
    )

    colors = [
        "#9CA3AF"
        for _ in values
    ]

    colors[-1] = "#2563EB"

    bars = ax.bar(
        names,
        values,
        color=colors,
        width=0.6
    )

    ax.bar_label(
        bars,
        labels=[
            f"{value:.{decimals}f}"
            for value in values
        ],
        padding=5,
        fontsize=11
    )

    ax.set_ylabel(ylabel)

    ax.set_title(
        title,
        fontsize=15,
        fontweight="bold"
    )

    ax.set_ylim(
        0, max(values) * 1.18
    )

    ax.grid(
        axis="y",
        alpha=0.25
    )

    ax.set_axisbelow(True)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.savefig(
        OUTPUT_FOLDER / filename,
        dpi=300,
        bbox_inches="tight",
        facecolor="white"
    )

    plt.close(fig)

    print(f"Saved: {filename}")


# ==========================================
# 5. Create improvement distribution
# ==========================================

def create_distribution(details):

    improved = 0
    unchanged = 0
    worse = 0

    for row in details:

        rolling = float(
            row["rolling_rmse"]
        )

        selective = float(
            row["selective_rmse"]
        )

        if np.isclose(
            rolling,
            selective,
            rtol=0,
            atol=1e-6
        ):
            unchanged += 1

        elif selective < rolling:
            improved += 1

        else:
            worse += 1

    labels = [
        "Improved",
        "Unchanged",
        "Worse"
    ]

    counts = [
        improved,
        unchanged,
        worse
    ]

    fig, ax = plt.subplots(
        figsize=(8, 6),
        layout="constrained"
    )

    bars = ax.bar(
        labels,
        counts,
        color=[
            "#16A34A",
            "#9CA3AF",
            "#DC2626"
        ],
        width=0.6
    )

    ax.bar_label(
        bars,
        labels=[
            f"{count} ({count / len(details):.0%})"
            for count in counts
        ],
        padding=5,
        fontsize=12
    )

    ax.set_title(
        "RMSE Performance Across Test Images",
        fontsize=15,
        fontweight="bold"
    )

    ax.set_ylabel("Number of Images")

    ax.set_ylim(
        0, max(counts) * 1.25
    )

    ax.grid(
        axis="y",
        alpha=0.25
    )

    ax.set_axisbelow(True)

    fig.savefig(
        OUTPUT_FOLDER / "rmse_distribution.png",
        dpi=300,
        bbox_inches="tight",
        facecolor="white"
    )

    plt.close(fig)

    print("Saved: rmse_distribution.png")


# ==========================================
# 6. Individual RMSE differences
# ==========================================

def create_difference_chart(details):

    differences = [
        float(row["rolling_rmse"])
        - float(row["selective_rmse"])
        for row in details
    ]

    filenames = [
        Path(row["filename"]).stem
        for row in details
    ]

    colors = [
        "#16A34A" if value > 1e-6
        else "#DC2626" if value < -1e-6
        else "#9CA3AF"
        for value in differences
    ]

    fig, ax = plt.subplots(
        figsize=(17, 6),
        layout="constrained"
    )

    ax.bar(
        filenames,
        differences,
        color=colors
    )

    ax.axhline(
        0,
        color="black",
        linewidth=1
    )

    ax.set_title(
        "Per-Image RMSE Improvement of SCARB",
        fontsize=15,
        fontweight="bold"
    )

    ax.set_xlabel("Test Image ID")

    ax.set_ylabel(
        "Rolling-Ball RMSE - SCARB RMSE"
    )

    ax.tick_params(
        axis="x",
        labelrotation=90,
        labelsize=8
    )

    ax.grid(
        axis="y",
        alpha=0.25
    )

    ax.set_axisbelow(True)

    fig.savefig(
        OUTPUT_FOLDER / "per_image_improvement.png",
        dpi=300,
        bbox_inches="tight",
        facecolor="white"
    )

    plt.close(fig)

    print("Saved: per_image_improvement.png")


# ==========================================
# 7. Main program
# ==========================================

def main():

    print("Generating final report figures...\n")

    summary, details = load_results()

    # Successful examples
    create_comparison(
        "13602.png",
        "Successful Correction"
    )

    create_comparison(
        "13608.png",
        "Successful Correction"
    )

    create_comparison(
        "13957.png",
        "Successful Correction"
    )

    # Unchanged example
    create_comparison(
        "13518.png",
        "Unchanged Correction"
    )

    # Failure examples
    create_comparison(
        "14057.png",
        "Failure Case"
    )

    create_comparison(
        "14000.png",
        "Failure Case"
    )

    # Performance chart labels
    names = [
        "Original",
        "Uniform\nBrightening",
        "Standard\nRolling-Ball",
        "Proposed\nSCARB"
    ]

    rmse_values = [
        float(row["mean_rmse"])
        for row in summary
    ]

    ssim_values = [
        float(row["mean_ssim"])
        for row in summary
    ]

    time_values = [
        float(row["mean_processing_time"])
        for row in summary[1:]
    ]

    create_metric_chart(
        names,
        rmse_values,
        "Mean RMSE (Lower is Better)",
        "Mean RMSE Comparison",
        "mean_rmse_comparison.png",
        2
    )

    create_metric_chart(
        names,
        ssim_values,
        "Mean SSIM (Higher is Better)",
        "Mean SSIM Comparison",
        "mean_ssim_comparison.png",
        4
    )

    create_metric_chart(
        names[1:],
        time_values,
        "Processing Time (Seconds)",
        "Average Processing Time Comparison",
        "processing_time_comparison.png",
        4
    )

    create_distribution(details)

    create_difference_chart(details)

    print("\nAll figures generated successfully!")

    print(f"Output folder: {OUTPUT_FOLDER}")


if __name__ == "__main__":
    main()
