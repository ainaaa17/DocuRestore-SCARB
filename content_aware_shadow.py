
import csv
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance
from scipy import ndimage as ndi
from skimage.filters import sobel
from skimage.metrics import structural_similarity
from skimage.restoration import rolling_ball


# ==========================================
# 1. Standard rolling-ball correction
# ==========================================

def correct_shadow(pixels, radius=10):
    inverted = 255.0 - pixels

    background = 255.0 - rolling_ball(
        inverted, radius=radius
    )

    target = np.percentile(background, 90)

    corrected = pixels * target / np.maximum(
        background, 1.0
    )

    return np.clip(corrected, 0, 255)


# ==========================================
# 2. Detect possible document graphics
# ==========================================

def detect_graphics(pixels):

    normalized = pixels / 255.0

    # Reduce small texture and noise
    smoothed = ndi.gaussian_filter(
        normalized, sigma=2
    )

    # Detect strong edges
    edges = sobel(smoothed)

    threshold = max(
        np.percentile(edges, 95),
        0.02
    )

    edge_mask = edges > threshold

    # Connect nearby edges
    connected = ndi.binary_closing(
        edge_mask,
        iterations=4
    )

    # Fill enclosed regions
    filled = ndi.binary_fill_holes(connected)

    # Identify connected regions
    labels, count = ndi.label(filled)

    sizes = np.bincount(labels.ravel())

    # Ignore small regions such as individual letters
    minimum_area = max(
        500,
        int(pixels.size * 0.001)
    )

    valid = sizes >= minimum_area
    valid[0] = False

    graphics_mask = valid[labels]

    # Smooth mask boundaries
    soft_mask = ndi.gaussian_filter(
        graphics_mask.astype(np.float32),
        sigma=3
    )

    return np.clip(soft_mask, 0, 1)


# ==========================================
# 3. Content-aware correction
# ==========================================

def content_aware_correction(
        original,
        rolling,
        graphics_mask,
        strength
):

    protection = graphics_mask * strength

    corrected = (
        rolling * (1.0 - protection)
        + original * protection
    )

    return np.clip(corrected, 0, 255)


# ==========================================
# 4. Evaluation metrics
# ==========================================

def measure_quality(image, reference):

    image = np.asarray(
        image, dtype=np.float64
    )

    reference = np.asarray(
        reference, dtype=np.float64
    )

    rmse = np.sqrt(
        np.mean((image - reference) ** 2)
    )

    ssim = structural_similarity(
        reference,
        image,
        data_range=255
    )

    return rmse, ssim


# ==========================================
# 5. Project settings
# ==========================================

project_folder = Path(__file__).resolve().parent

validation_folder = (
    project_folder / "data" / "val"
)

image_paths = sorted(
    (validation_folder / "img").glob("*.png")
)

if len(image_paths) != 10:
    raise ValueError(
        f"Expected 10 validation images. "
        f"Found {len(image_paths)}."
    )

strengths = [
    0.00,
    0.25,
    0.50,
    0.75,
    1.00
]

rows = []


# ==========================================
# 6. Process validation images
# ==========================================

for index, path in enumerate(
        image_paths, start=1
):

    print(
        f"\nProcessing {index}/10: {path.name}",
        flush=True
    )

    with Image.open(path) as source:
        page = source.convert("L")

    original = np.asarray(
        page, dtype=np.float32
    )

    reference_path = (
        validation_folder / "gt" / path.name
    )

    with Image.open(reference_path) as source:
        reference = np.asarray(
            source.convert("L"),
            dtype=np.float64
        )

    if original.shape != reference.shape:
        raise ValueError(
            f"Dimensions do not match: {path.name}"
        )

    # Baseline 1: original
    original_rmse, original_ssim = (
        measure_quality(original, reference)
    )

    # Baseline 2: uniform brightening
    uniform = ImageEnhance.Brightness(
        page
    ).enhance(1.10)

    uniform_rmse, uniform_ssim = (
        measure_quality(uniform, reference)
    )

    # Baseline 3: rolling-ball
    print(
        "Calculating rolling-ball correction...",
        flush=True
    )

    rolling = correct_shadow(original, radius=10)

    rolling_rmse, rolling_ssim = (
        measure_quality(rolling, reference)
    )

    # Detect possible graphics
    print(
        "Detecting possible document graphics...",
        flush=True
    )

    graphics_mask = detect_graphics(original)

    coverage = np.mean(graphics_mask) * 100

    print(
        f"Estimated graphics coverage: "
        f"{coverage:.2f}%"
    )

    row = {
        "filename": path.name,
        "graphics_coverage": coverage,
        "original_rmse": original_rmse,
        "original_ssim": original_ssim,
        "uniform_rmse": uniform_rmse,
        "uniform_ssim": uniform_ssim,
        "rolling_rmse": rolling_rmse,
        "rolling_ssim": rolling_ssim
    }

    # Evaluate different protection strengths
    for strength in strengths:

        corrected = content_aware_correction(
            original,
            rolling,
            graphics_mask,
            strength
        )

        rmse, ssim = measure_quality(
            corrected, reference
        )

        row[f"strength_{strength:.2f}_rmse"] = rmse
        row[f"strength_{strength:.2f}_ssim"] = ssim

        print(
            f"Protection {strength:.2f}: "
            f"RMSE = {rmse:.2f}, "
            f"SSIM = {ssim:.4f}"
        )

    rows.append(row)


# ==========================================
# 7. Baseline summary
# ==========================================

print("\nBASELINE VALIDATION RESULTS")

print(
    f"{'Method':<25}"
    f"{'Mean RMSE':>12}"
    f"{'Mean SSIM':>12}"
)

for method, label in [
    ("original", "Original"),
    ("uniform", "Uniform brightening"),
    ("rolling", "Rolling-ball R10")
]:

    mean_rmse = np.mean([
        row[f"{method}_rmse"]
        for row in rows
    ])

    mean_ssim = np.mean([
        row[f"{method}_ssim"]
        for row in rows
    ])

    print(
        f"{label:<25}"
        f"{mean_rmse:>12.2f}"
        f"{mean_ssim:>12.4f}"
    )


# ==========================================
# 8. Content-aware summary
# ==========================================

print("\nCONTENT-AWARE VALIDATION RESULTS")

print(
    f"{'Protection':<15}"
    f"{'Mean RMSE':>12}"
    f"{'Mean SSIM':>12}"
)

summary = []

for strength in strengths:

    mean_rmse = np.mean([
        row[f"strength_{strength:.2f}_rmse"]
        for row in rows
    ])

    mean_ssim = np.mean([
        row[f"strength_{strength:.2f}_ssim"]
        for row in rows
    ])

    summary.append({
        "protection_strength": strength,
        "mean_rmse": mean_rmse,
        "mean_ssim": mean_ssim
    })

    print(
        f"{strength:<15.2f}"
        f"{mean_rmse:>12.2f}"
        f"{mean_ssim:>12.4f}"
    )


# ==========================================
# 9. Select best validation setting
# ==========================================

best = min(
    summary,
    key=lambda item: item["mean_rmse"]
)

print("\nBEST CONTENT-AWARE SETTING")

print(
    f"Protection strength: "
    f"{best['protection_strength']:.2f}"
)

print(
    f"Mean RMSE: "
    f"{best['mean_rmse']:.2f}"
)

print(
    f"Mean SSIM: "
    f"{best['mean_ssim']:.4f}"
)


# ==========================================
# 10. Save experimental results
# ==========================================

details_path = (
    project_folder
    / "content_aware_validation_details.csv"
)

with details_path.open(
        "w", newline="", encoding="utf-8"
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=list(rows[0])
    )

    writer.writeheader()
    writer.writerows(rows)


summary_path = (
    project_folder
    / "content_aware_validation_results.csv"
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


print(f"\nDetails saved to: {details_path}")
print(f"Summary saved to: {summary_path}")

print("\nExperiment completed successfully.")
