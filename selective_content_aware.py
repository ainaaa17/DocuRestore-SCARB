
import csv
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance
from scipy import ndimage as ndi
from skimage.filters import sobel
from skimage.metrics import structural_similarity
from skimage.restoration import rolling_ball
from skimage.measure import regionprops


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
# 2. Improved graphics detection
# ==========================================

def detect_graphics(pixels, min_thickness):

    normalized = pixels / 255.0

    smoothed = ndi.gaussian_filter(
        normalized, sigma=2
    )

    edges = sobel(smoothed)

    threshold = max(
        np.percentile(edges, 95),
        0.02
    )

    edge_mask = edges > threshold

    connected = ndi.binary_closing(
        edge_mask,
        iterations=4
    )

    filled = ndi.binary_fill_holes(connected)

    labels, count = ndi.label(filled)

    minimum_area = max(
        500,
        int(pixels.size * 0.001)
    )

    graphics_mask = np.zeros(
        pixels.shape, dtype=bool
    )

    for region in regionprops(labels):

        # Reject small regions
        if region.area < minimum_area:
            continue

        min_row, min_col, max_row, max_col = (
            region.bbox
        )

        height = max_row - min_row
        width = max_col - min_col

        # Reject thin regions
        if min(height, width) < min_thickness:
            continue

        aspect_ratio = max(
            height, width
        ) / max(min(height, width), 1)

        # Reject extremely elongated regions
        if aspect_ratio > 30:
            continue

        # Reject sparse connected regions
        if region.extent < 0.30:
            continue

        # Estimate actual region thickness
        region_image = np.pad(
            region.image, 1,
            constant_values=False
        )

        distance = ndi.distance_transform_edt(
            region_image
        )

        thickness = 2 * np.max(distance)

        if thickness < min_thickness:
            continue

        graphics_mask[
            min_row:max_row,
            min_col:max_col
        ] |= region.image

    soft_mask = ndi.gaussian_filter(
        graphics_mask.astype(np.float32),
        sigma=3
    )

    return np.clip(soft_mask, 0, 1)


# ==========================================
# 3. Selective content-aware correction
# ==========================================

def selective_correction(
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

def main():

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

    thickness_values = [10, 15, 20, 30]

    strengths = [0.25, 0.50, 0.75, 1.00]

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

        uniform = ImageEnhance.Brightness(
            page
        ).enhance(1.10)

        print(
            "Calculating rolling-ball correction...",
            flush=True
        )

        rolling = correct_shadow(original, radius=10)

        row = {"filename": path.name}

        for method, image in [
            ("original", original),
            ("uniform", uniform),
            ("rolling", rolling)
        ]:

            rmse, ssim = measure_quality(
                image, reference
            )

            row[f"{method}_rmse"] = rmse
            row[f"{method}_ssim"] = ssim

        for thickness in thickness_values:

            graphics_mask = detect_graphics(
                original, thickness
            )

            coverage = np.mean(graphics_mask) * 100

            row[f"thickness_{thickness}_coverage"] = (
                coverage
            )

            print(
                f"\nMinimum thickness: {thickness}"
                f" | Coverage: {coverage:.2f}%"
            )

            for strength in strengths:

                corrected = selective_correction(
                    original,
                    rolling,
                    graphics_mask,
                    strength
                )

                rmse, ssim = measure_quality(
                    corrected, reference
                )

                key = (
                    f"t{thickness}_s{strength:.2f}"
                )

                row[f"{key}_rmse"] = rmse
                row[f"{key}_ssim"] = ssim

                print(
                    f"Protection {strength:.2f}: "
                    f"RMSE = {rmse:.2f}, "
                    f"SSIM = {ssim:.4f}"
                )

        rows.append(row)


    # ==========================================
    # 7. Baseline results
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
    # 8. Selective correction results
    # ==========================================

    print("\nSELECTIVE VALIDATION RESULTS")

    print(
        f"{'Thickness':>12}"
        f"{'Protection':>12}"
        f"{'Mean RMSE':>12}"
        f"{'Mean SSIM':>12}"
        f"{'Coverage %':>12}"
    )

    summary = []

    for thickness in thickness_values:

        mean_coverage = np.mean([
            row[f"thickness_{thickness}_coverage"]
            for row in rows
        ])

        for strength in strengths:

            key = f"t{thickness}_s{strength:.2f}"

            mean_rmse = np.mean([
                row[f"{key}_rmse"]
                for row in rows
            ])

            mean_ssim = np.mean([
                row[f"{key}_ssim"]
                for row in rows
            ])

            summary.append({
                "minimum_thickness": thickness,
                "protection_strength": strength,
                "mean_rmse": mean_rmse,
                "mean_ssim": mean_ssim,
                "mean_coverage": mean_coverage
            })

            print(
                f"{thickness:>12}"
                f"{strength:>12.2f}"
                f"{mean_rmse:>12.2f}"
                f"{mean_ssim:>12.4f}"
                f"{mean_coverage:>12.2f}"
            )


    # ==========================================
    # 9. Select best validation setting
    # ==========================================

    best = min(
        summary,
        key=lambda item: item["mean_rmse"]
    )

    baseline_rmse = np.mean([
        row["rolling_rmse"]
        for row in rows
    ])

    baseline_ssim = np.mean([
        row["rolling_ssim"]
        for row in rows
    ])

    print("\nBEST SELECTIVE SETTING")

    print(
        f"Minimum thickness: "
        f"{best['minimum_thickness']}"
    )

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

    improvement = (
        (baseline_rmse - best["mean_rmse"])
        / baseline_rmse
    ) * 100

    print(
        f"RMSE improvement over rolling-ball: "
        f"{improvement:.2f}%"
    )

    print(
        f"SSIM difference: "
        f"{best['mean_ssim'] - baseline_ssim:+.4f}"
    )

    if best["mean_rmse"] >= baseline_rmse:
        print(
            "Selective correction did not improve "
            "mean RMSE over standard rolling-ball."
        )


    # ==========================================
    # 10. Save experimental results
    # ==========================================

    details_path = (
        project_folder
        / "selective_validation_details.csv"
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
        / "selective_validation_results.csv"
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


if __name__ == "__main__":
    main()
