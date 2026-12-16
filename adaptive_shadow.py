
import csv
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance
from scipy.ndimage import gaussian_filter, minimum_filter
from skimage.metrics import structural_similarity
from skimage.restoration import rolling_ball


# Original rolling-ball method
def correct_shadow(pixels, radius=10):
    inverted = 255.0 - pixels
    background = 255.0 - rolling_ball(
        inverted, radius=radius
    )

    target = np.percentile(background, 90)

    corrected = pixels * target / np.maximum(
        background, 1.0
    )

    return np.clip(corrected, 0, 255), background


# Estimate uneven lighting
def measure_lighting(background):
    smooth_background = gaussian_filter(
        background, sigma=20
    )

    variation = (
        np.percentile(smooth_background, 90)
        - np.percentile(smooth_background, 10)
    )

    return variation


# Identify possible large dark regions
def detect_dark_regions(pixels):
    dark = (pixels < 120).astype(np.float32)

    # Remove small dark regions such as thin text
    large_dark = minimum_filter(dark, size=15)

    # Smooth the protection mask
    protection_mask = gaussian_filter(
        large_dark, sigma=5
    )

    return np.clip(protection_mask, 0, 1)


# Adaptive shadow removal
def adaptive_correction(
    uniform,
    rolling,
    variation,
    protection_mask,
    threshold,
    protection_strength
):
    if variation <= threshold:
        return uniform.copy(), "Uniform"

    weight = protection_mask * protection_strength

    corrected = (
        rolling * (1 - weight)
        + uniform * weight
    )

    return np.clip(corrected, 0, 255), "Protected rolling-ball"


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


# Candidate settings
thresholds = [10, 20, 30, 40]
protection_strengths = [0.0, 0.5, 1.0]

settings = [
    (threshold, strength)
    for threshold in thresholds
    for strength in protection_strengths
]

results = {
    setting: [] for setting in settings
}

baseline_results = []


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

    rolling, background = correct_shadow(
        original, radius=10
    )

    variation = measure_lighting(background)

    protection_mask = detect_dark_regions(
        original
    )

    print(f"Lighting variation: {variation:.2f}")

    uniform_rmse, uniform_ssim = measure_quality(
        uniform, reference
    )

    rolling_rmse, rolling_ssim = measure_quality(
        rolling, reference
    )

    baseline_results.append({
        "uniform_rmse": uniform_rmse,
        "uniform_ssim": uniform_ssim,
        "rolling_rmse": rolling_rmse,
        "rolling_ssim": rolling_ssim
    })

    for threshold, strength in settings:

        adaptive, method = adaptive_correction(
            uniform,
            rolling,
            variation,
            protection_mask,
            threshold,
            strength
        )

        rmse, ssim = measure_quality(
            adaptive, reference
        )

        results[(threshold, strength)].append({
            "filename": path.name,
            "rmse": rmse,
            "ssim": ssim,
            "method": method
        })


# Display baseline results
print("\nBASELINE VALIDATION RESULTS")

for method in ["uniform", "rolling"]:

    mean_rmse = np.mean([
        row[f"{method}_rmse"]
        for row in baseline_results
    ])

    mean_ssim = np.mean([
        row[f"{method}_ssim"]
        for row in baseline_results
    ])

    print(
        f"{method}: RMSE = {mean_rmse:.2f}, "
        f"SSIM = {mean_ssim:.4f}"
    )


# Compare adaptive settings
print("\nADAPTIVE VALIDATION RESULTS")

print(
    f"{'Threshold':>10} "
    f"{'Protection':>12} "
    f"{'RMSE':>10} "
    f"{'SSIM':>10} "
    f"{'Uniform':>9}"
)

summary = []

for (threshold, strength), rows in results.items():

    mean_rmse = np.mean([
        row["rmse"] for row in rows
    ])

    mean_ssim = np.mean([
        row["ssim"] for row in rows
    ])

    uniform_count = sum(
        row["method"] == "Uniform"
        for row in rows
    )

    summary.append({
        "threshold": threshold,
        "protection_strength": strength,
        "mean_rmse": mean_rmse,
        "mean_ssim": mean_ssim,
        "uniform_count": uniform_count
    })

    print(
        f"{threshold:>10} "
        f"{strength:>12.2f} "
        f"{mean_rmse:>10.2f} "
        f"{mean_ssim:>10.4f} "
        f"{uniform_count:>9}"
    )


# Select the settings with the lowest RMSE
best = min(
    summary,
    key=lambda row: (
        row["mean_rmse"],
        -row["mean_ssim"]
    )
)

print("\nSELECTED ADAPTIVE SETTINGS")

print(f"Lighting threshold: {best['threshold']}")

print(
    f"Protection strength: "
    f"{best['protection_strength']}"
)

print(f"Mean RMSE: {best['mean_rmse']:.2f}")
print(f"Mean SSIM: {best['mean_ssim']:.4f}")


# Save validation results
output_path = (
    project_folder
    / "adaptive_validation_results.csv"
)

with output_path.open(
    "w", newline="", encoding="utf-8"
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=list(summary[0])
    )

    writer.writeheader()
    writer.writerows(summary)

print(f"\nResults saved to: {output_path}")
