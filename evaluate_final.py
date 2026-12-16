
import csv
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance

from selective_content_aware import (
    correct_shadow,
    detect_graphics,
    selective_correction,
    measure_quality
)


# ==========================================
# 1. Fixed parameters from validation
# ==========================================

BRIGHTNESS_FACTOR = 1.10
RADIUS = 10
MINIMUM_THICKNESS = 30
PROTECTION_STRENGTH = 0.50


# ==========================================
# 2. Main evaluation
# ==========================================

def main():

    project_folder = Path(__file__).resolve().parent

    final_folder = (
        project_folder / "data" / "final_test"
    )

    image_paths = sorted(
        (final_folder / "img").glob("*.png")
    )

    if len(image_paths) != 50:
        raise ValueError(
            f"Expected 50 final test images. "
            f"Found {len(image_paths)}."
        )

    # Check for repeated filenames
    previous_names = set()

    for folder_name in ["val", "test"]:

        previous_folder = (
            project_folder / "data"
            / folder_name / "img"
        )

        previous_names.update(
            path.name
            for path in previous_folder.glob("*.png")
        )

    duplicates = [
        path.name
        for path in image_paths
        if path.name in previous_names
    ]

    if duplicates:
        raise ValueError(
            f"Previously used filenames: {duplicates}"
        )

    rows = []

    output_folder = (
        project_folder / "final_corrected_images"
    )

    output_folder.mkdir(exist_ok=True)

    for index, path in enumerate(
            image_paths, start=1
    ):

        print(
            f"\nProcessing {index}/50: {path.name}",
            flush=True
        )

        with Image.open(path) as source:
            page = source.convert("L")

        original = np.asarray(
            page, dtype=np.float32
        )

        reference_path = (
            final_folder / "gt" / path.name
        )

        if not reference_path.exists():
            raise FileNotFoundError(
                f"Missing reference: {reference_path}"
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

        row = {"filename": path.name}


        # ==========================================
        # 3. Original image
        # ==========================================

        rmse, ssim = measure_quality(
            original, reference
        )

        row["original_rmse"] = rmse
        row["original_ssim"] = ssim


        # ==========================================
        # 4. Uniform brightening
        # ==========================================

        start = time.perf_counter()

        uniform = ImageEnhance.Brightness(
            page
        ).enhance(BRIGHTNESS_FACTOR)

        uniform_time = time.perf_counter() - start

        rmse, ssim = measure_quality(
            uniform, reference
        )

        row["uniform_rmse"] = rmse
        row["uniform_ssim"] = ssim
        row["uniform_time"] = uniform_time


        # ==========================================
        # 5. Standard rolling-ball correction
        # ==========================================

        start = time.perf_counter()

        rolling = correct_shadow(
            original, radius=RADIUS
        )

        rolling_time = time.perf_counter() - start

        rmse, ssim = measure_quality(
            rolling, reference
        )

        row["rolling_rmse"] = rmse
        row["rolling_ssim"] = ssim
        row["rolling_time"] = rolling_time


        # ==========================================
        # 6. Proposed selective correction
        # ==========================================

        start = time.perf_counter()

        graphics_mask = detect_graphics(
            original,
            MINIMUM_THICKNESS
        )

        selective = selective_correction(
            original,
            rolling,
            graphics_mask,
            PROTECTION_STRENGTH
        )

        additional_time = (
            time.perf_counter() - start
        )

        selective_time = (
            rolling_time + additional_time
        )

        rmse, ssim = measure_quality(
            selective, reference
        )

        row["selective_rmse"] = rmse
        row["selective_ssim"] = ssim
        row["selective_time"] = selective_time

        row["graphics_coverage"] = (
            np.mean(graphics_mask) * 100
        )


        # ==========================================
        # 7. Save corrected image
        # ==========================================

        corrected_image = Image.fromarray(
            np.rint(
                np.clip(selective, 0, 255)
            ).astype(np.uint8)
        )

        corrected_image.save(
            output_folder / path.name
        )

        rows.append(row)

        print(
            f"Rolling-ball RMSE: "
            f"{row['rolling_rmse']:.2f}"
        )

        print(
            f"Selective RMSE: "
            f"{row['selective_rmse']:.2f}"
        )

        print(
            f"Graphics coverage: "
            f"{row['graphics_coverage']:.2f}%"
        )


    # ==========================================
    # 8. Save detailed results
    # ==========================================

    details_path = (
        project_folder / "final_test_details.csv"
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


    # ==========================================
    # 9. Calculate summary results
    # ==========================================

    print("\nFINAL EVALUATION — 50 TEST IMAGES")

    print(
        f"{'Method':<30}"
        f"{'Mean RMSE':>12}"
        f"{'Mean SSIM':>12}"
        f"{'Time (s)':>12}"
    )

    summary = []

    for method, label in [

        ("original", "Original"),

        ("uniform", "Uniform brightening"),

        ("rolling", "Standard rolling-ball"),

        ("selective", "Selective content-aware")

    ]:

        mean_rmse = np.mean([
            row[f"{method}_rmse"]
            for row in rows
        ])

        mean_ssim = np.mean([
            row[f"{method}_ssim"]
            for row in rows
        ])

        mean_time = (
            np.mean([
                row[f"{method}_time"]
                for row in rows
            ])
            if method != "original"
            else 0.0
        )

        summary.append({
            "method": label,
            "mean_rmse": mean_rmse,
            "mean_ssim": mean_ssim,
            "mean_processing_time": mean_time
        })

        print(
            f"{label:<30}"
            f"{mean_rmse:>12.2f}"
            f"{mean_ssim:>12.4f}"
            f"{mean_time:>12.4f}"
        )


    # ==========================================
    # 10. Compare proposed method with baseline
    # ==========================================

    rolling_rmse = np.mean([
        row["rolling_rmse"]
        for row in rows
    ])

    selective_rmse = np.mean([
        row["selective_rmse"]
        for row in rows
    ])

    rolling_ssim = np.mean([
        row["rolling_ssim"]
        for row in rows
    ])

    selective_ssim = np.mean([
        row["selective_ssim"]
        for row in rows
    ])

    improvement = (
        (rolling_rmse - selective_rmse)
        / rolling_rmse
    ) * 100

    print("\nPROPOSED METHOD PERFORMANCE")

    print(
        f"RMSE improvement over rolling-ball: "
        f"{improvement:.2f}%"
    )

    print(
        f"SSIM difference: "
        f"{selective_ssim - rolling_ssim:+.4f}"
    )

    for metric in ["rmse", "ssim"]:

        wins = 0
        ties = 0
        losses = 0

        for row in rows:

            proposed = row[f"selective_{metric}"]
            baseline = row[f"rolling_{metric}"]

            if np.isclose(
                    proposed,
                    baseline,
                    rtol=0,
                    atol=1e-6
            ):
                ties += 1

            elif (
                (metric == "rmse" and proposed < baseline)
                or
                (metric == "ssim" and proposed > baseline)
            ):
                wins += 1

            else:
                losses += 1

        print(f"\n{metric.upper()} comparison:")
        print(f"Improved: {wins}/50")
        print(f"Unchanged: {ties}/50")
        print(f"Worse: {losses}/50")


    # ==========================================
    # 11. Save summary
    # ==========================================

    summary_path = (
        project_folder / "final_test_summary.csv"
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
    print(f"Corrected images: {output_folder}")

    print("\nFinal evaluation completed successfully.")


if __name__ == "__main__":
    main()
