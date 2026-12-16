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

from morphological_shadow import (
    morphological_correction
)


# 1. Fixed parameters from validation

BRIGHTNESS_FACTOR = 1.10
RADIUS = 10
KERNEL_SIZE = 11
MINIMUM_THICKNESS = 30
PROTECTION_STRENGTH = 0.50

METHODS = [
    ("original", "Original"),
    ("uniform", "Uniform brightening"),
    ("rolling", "Standard rolling-ball"),
    ("morphological", "Morphological K11"),
    ("selective", "Proposed SCARB")
]


# 2. Main experiment

def main():

    project_folder = Path(__file__).resolve().parent

    test_folder = (
        project_folder / "data" / "shadow_stress"
    )

    image_paths = sorted(
        (test_folder / "img").glob("*.png")
    )

    if len(image_paths) != 30:
        raise ValueError(
            f"Expected 30 shadow stress images. "
            f"Found {len(image_paths)}."
        )

    rows = []

    output_folder = (
        project_folder / "shadow_stress_corrected_images"
    )

    output_folder.mkdir(exist_ok=True)

    for method, label in METHODS:

        (output_folder / method).mkdir(
            exist_ok=True
        )

    # 3. Process each image

    for index, path in enumerate(
            image_paths, start=1
    ):

        print(
            f"\nProcessing {index}/30: {path.name}",
            flush=True
        )

        with Image.open(path) as source:

            page = source.convert("L")

            original = np.asarray(
                page,
                dtype=np.float32
            )

        reference_path = (
            test_folder / "gt" / path.name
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

        results = {}

        # 4. Original image

        results["original"] = (
            original, 0.0
        )

        # 5. Uniform brightening

        start = time.perf_counter()

        uniform = ImageEnhance.Brightness(
            page
        ).enhance(BRIGHTNESS_FACTOR)

        uniform_time = (
            time.perf_counter() - start
        )

        results["uniform"] = (
            uniform,
            uniform_time
        )

        # 6. Standard rolling-ball

        start = time.perf_counter()

        rolling = correct_shadow(
            original,
            radius=RADIUS
        )

        rolling_time = (
            time.perf_counter() - start
        )

        results["rolling"] = (
            rolling,
            rolling_time
        )

        # 7. Morphological correction

        start = time.perf_counter()

        morphological = morphological_correction(
            original,
            KERNEL_SIZE
        )

        morphological_time = (
            time.perf_counter() - start
        )

        results["morphological"] = (
            morphological,
            morphological_time
        )

        # 8. Proposed SCARB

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

        selective_time = (
            rolling_time
            + time.perf_counter()
            - start
        )

        results["selective"] = (
            selective,
            selective_time
        )

        row["graphics_coverage"] = (
            np.mean(graphics_mask) * 100
        )

        # 9. Measure and save every result

        for method, label in METHODS:

            image, elapsed = results[method]

            rmse, ssim = measure_quality(
                image,
                reference
            )

            row[f"{method}_rmse"] = rmse
            row[f"{method}_ssim"] = ssim
            row[f"{method}_time"] = elapsed

            print(
                f"{label:<25}"
                f"RMSE = {rmse:>7.2f} | "
                f"SSIM = {ssim:.4f}"
            )

            saved_image = Image.fromarray(
                np.rint(
                    np.clip(
                        np.asarray(image),
                        0,
                        255
                    )
                ).astype(np.uint8)
            )

            saved_image.save(
                output_folder
                / method
                / path.name
            )

        # 10. Paired performance differences

        row["scarb_vs_rolling_rmse_gain"] = (
            row["rolling_rmse"]
            - row["selective_rmse"]
        )

        row["scarb_vs_morph_rmse_gain"] = (
            row["morphological_rmse"]
            - row["selective_rmse"]
        )

        row["scarb_vs_rolling_ssim_gain"] = (
            row["selective_ssim"]
            - row["rolling_ssim"]
        )

        row["scarb_vs_morph_ssim_gain"] = (
            row["selective_ssim"]
            - row["morphological_ssim"]
        )

        rows.append(row)

    # 11. Calculate average results

    print("\nCONTROLLED SHADOW STRESS EVALUATION")

    print(
        f"{'Method':<28}"
        f"{'Mean RMSE':>12}"
        f"{'Mean SSIM':>12}"
        f"{'Time (s)':>12}"
    )

    summary = []

    for method, label in METHODS:

        mean_rmse = np.mean([
            row[f"{method}_rmse"]
            for row in rows
        ])

        mean_ssim = np.mean([
            row[f"{method}_ssim"]
            for row in rows
        ])

        mean_time = np.mean([
            row[f"{method}_time"]
            for row in rows
        ])

        summary.append({
            "method": label,
            "mean_rmse": mean_rmse,
            "mean_ssim": mean_ssim,
            "mean_time": mean_time
        })

        print(
            f"{label:<28}"
            f"{mean_rmse:>12.2f}"
            f"{mean_ssim:>12.4f}"
            f"{mean_time:>12.4f}"
        )

    # 12. Compare SCARB against both baselines

    print("\nPAIRED RMSE COMPARISON")

    for baseline, label in [
        ("rolling", "Rolling-ball"),
        ("morphological", "Morphological")
    ]:

        differences = np.array([
            row[f"{baseline}_rmse"]
            - row["selective_rmse"]
            for row in rows
        ])

        improved = np.sum(
            differences > 0.000001
        )

        unchanged = np.sum(
            np.abs(differences) <= 0.000001
        )

        worse = np.sum(
            differences < -0.000001
        )

        print(f"\nSCARB vs {label}")

        print(f"Improved: {improved}/30")
        print(f"Unchanged: {unchanged}/30")
        print(f"Worse: {worse}/30")

        print(
            f"Mean RMSE gain: "
            f"{np.mean(differences):.4f}"
        )

    # 13. Paired SSIM comparison

    print("\nPAIRED SSIM COMPARISON")

    for baseline, label in [
        ("rolling", "Rolling-ball"),
        ("morphological", "Morphological")
    ]:

        differences = np.array([
            row["selective_ssim"]
            - row[f"{baseline}_ssim"]
            for row in rows
        ])

        improved = np.sum(
            differences > 0.000001
        )

        unchanged = np.sum(
            np.abs(differences) <= 0.000001
        )

        worse = np.sum(
            differences < -0.000001
        )

        print(f"\nSCARB vs {label}")

        print(f"Improved: {improved}/30")
        print(f"Unchanged: {unchanged}/30")
        print(f"Worse: {worse}/30")

        print(
            f"Mean SSIM gain: "
            f"{np.mean(differences):.6f}"
        )

    # 14. Save detailed results

    details_path = (
        project_folder
        / "shadow_stress_details.csv"
    )

    with details_path.open(
            "w",
            newline="",
            encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0])
        )

        writer.writeheader()
        writer.writerows(rows)

    # 15. Save summary results

    summary_path = (
        project_folder
        / "shadow_stress_summary.csv"
    )

    with summary_path.open(
            "w",
            newline="",
            encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(summary[0])
        )

        writer.writeheader()
        writer.writerows(summary)

    print(f"\nDetails saved to: {details_path}")
    print(f"Summary saved to: {summary_path}")
    print(f"Images saved to: {output_folder}")

    print("\nShadow stress evaluation completed.")


if __name__ == "__main__":
    main()