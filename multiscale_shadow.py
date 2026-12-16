
import csv
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance
from skimage.metrics import structural_similarity
from skimage.restoration import rolling_ball


# Estimate document background
def estimate_background(pixels, radius):
    inverted = 255.0 - pixels

    background = 255.0 - rolling_ball(
        inverted, radius=radius
    )

    return background


# Correct image using estimated background
def correct_with_background(pixels, background):
    target = np.percentile(background, 90)

    corrected = pixels * target / np.maximum(
        background, 1.0
    )

    return np.clip(corrected, 0, 255)


# Calculate RMSE and SSIM
def measure_quality(image, reference):
    image = np.asarray(image, dtype=np.float64)

    difference = image - reference

    rmse = np.sqrt(np.mean(difference ** 2))

    ssim = structural_similarity(
        reference,
        image,
        data_range=255
    )

    return rmse, ssim


# Dataset location
project_folder = Path(__file__).resolve().parent
val_folder = project_folder / "data" / "val"

image_paths = sorted(
    (val_folder / "img").glob("*.png")
)

if len(image_paths) != 10:
    raise ValueError(
        f"Expected 10 validation images. "
        f"Found {len(image_paths)}."
    )


# Candidate methods
methods = [
    "Original",
    "Uniform brightening",
    "Radius 10",
    "Radius 20",
    "Radius 30",
    "Multi-scale equal",
    "Multi-scale weighted",
    "Multi-scale 10+20",
    "Multi-scale 10+30"
]

results = {
    method: [] for method in methods
}

detail_rows = []


# Process validation images
for index, path in enumerate(image_paths, start=1):

    print(
        f"\nProcessing {index}/10: {path.name}",
        flush=True
    )

    with Image.open(path) as source:
        page = source.convert("L")

    with Image.open(
        val_folder / "gt" / path.name
    ) as source:

        reference = np.asarray(
            source.convert("L"),
            dtype=np.float64
        )

    original = np.asarray(
        page, dtype=np.float32
    )

    if original.shape != reference.shape:
        raise ValueError(
            f"Image dimensions do not match: {path.name}"
        )

    uniform = np.asarray(
        ImageEnhance.Brightness(page).enhance(1.10),
        dtype=np.float32
    )

    # Estimate background at three scales
    print("Estimating radius 10...", flush=True)
    bg10 = estimate_background(original, 10)

    print("Estimating radius 20...", flush=True)
    bg20 = estimate_background(original, 20)

    print("Estimating radius 30...", flush=True)
    bg30 = estimate_background(original, 30)

    # Single-scale correction
    rolling10 = correct_with_background(
        original, bg10
    )

    rolling20 = correct_with_background(
        original, bg20
    )

    rolling30 = correct_with_background(
        original, bg30
    )

    # Multi-scale background combinations
    bg_equal = (bg10 + bg20 + bg30) / 3

    bg_weighted = (
        0.60 * bg10
        + 0.25 * bg20
        + 0.15 * bg30
    )

    bg_10_20 = (
        0.75 * bg10
        + 0.25 * bg20
    )

    bg_10_30 = (
        0.75 * bg10
        + 0.25 * bg30
    )

    # Multi-scale correction
    multi_equal = correct_with_background(
        original, bg_equal
    )

    multi_weighted = correct_with_background(
        original, bg_weighted
    )

    multi_10_20 = correct_with_background(
        original, bg_10_20
    )

    multi_10_30 = correct_with_background(
        original, bg_10_30
    )

    outputs = {
        "Original": original,
        "Uniform brightening": uniform,
        "Radius 10": rolling10,
        "Radius 20": rolling20,
        "Radius 30": rolling30,
        "Multi-scale equal": multi_equal,
        "Multi-scale weighted": multi_weighted,
        "Multi-scale 10+20": multi_10_20,
        "Multi-scale 10+30": multi_10_30
    }

    # Evaluate each method
    for method, image in outputs.items():

        rmse, ssim = measure_quality(
            image, reference
        )

        row = {
            "filename": path.name,
            "method": method,
            "rmse": rmse,
            "ssim": ssim
        }

        results[method].append(row)
        detail_rows.append(row)

    print("Image completed.", flush=True)


# Summarise results
print("\nMULTI-SCALE VALIDATION RESULTS")

print(
    f"{'Method':<25}"
    f"{'Mean RMSE':>12}"
    f"{'Mean SSIM':>12}"
)

summary = []

for method, rows in results.items():

    mean_rmse = np.mean([
        row["rmse"] for row in rows
    ])

    mean_ssim = np.mean([
        row["ssim"] for row in rows
    ])

    summary.append({
        "method": method,
        "mean_rmse": mean_rmse,
        "mean_ssim": mean_ssim
    })

    print(
        f"{method:<25}"
        f"{mean_rmse:>12.2f}"
        f"{mean_ssim:>12.4f}"
    )


# Select best correction method
best = min(
    [
        row for row in summary
        if row["method"] != "Original"
    ],
    key=lambda row: (
        row["mean_rmse"],
        -row["mean_ssim"]
    )
)

print("\nBEST CORRECTION METHOD")
print(f"Method: {best['method']}")
print(f"Mean RMSE: {best['mean_rmse']:.2f}")
print(f"Mean SSIM: {best['mean_ssim']:.4f}")


# Save summary results
summary_path = (
    project_folder
    / "multiscale_validation_results.csv"
)

with summary_path.open(
    "w", newline="", encoding="utf-8"
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=list(summary[0])
    )

    writer.writeheader()
    writer.writerows(summary)


# Save individual image results
detail_path = (
    project_folder
    / "multiscale_validation_details.csv"
)

with detail_path.open(
    "w", newline="", encoding="utf-8"
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=list(detail_rows[0])
    )

    writer.writeheader()
    writer.writerows(detail_rows)


print(f"\nSummary saved to: {summary_path}")
print(f"Details saved to: {detail_path}")
