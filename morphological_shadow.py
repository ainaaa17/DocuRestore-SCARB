import csv
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

from selective_content_aware import (
    correct_shadow,
    measure_quality
)


# 1. Morphological background estimation

def morphological_correction(pixels, kernel_size):

    pixels = np.asarray(pixels, dtype=np.float32)

    # Estimate the document background
    background = ndi.grey_closing(
        pixels,
        size=(kernel_size, kernel_size)
    )

    # Smooth the estimated background
    background = ndi.gaussian_filter(
        background,
        sigma=3
    )

    # Estimate the desired brightness
    target = np.percentile(background, 90)

    # Correct uneven illumination
    corrected = (
        pixels * target
        / np.maximum(background, 1.0)
    )

    return np.clip(corrected, 0, 255)


# 2. Validation experiment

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

    kernel_sizes = [11, 21, 31, 51]

    rows = []

    # 3. Process validation images

    for index, path in enumerate(
            image_paths, start=1
    ):

        print(
            f"\nProcessing {index}/10: {path.name}",
            flush=True
        )

        with Image.open(path) as source:
            original = np.asarray(
                source.convert("L"),
                dtype=np.float32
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

        row = {"filename": path.name}

        # Original image

        rmse, ssim = measure_quality(
            original,
            reference
        )

        row["original_rmse"] = rmse
        row["original_ssim"] = ssim

        # Standard rolling-ball

        rolling = correct_shadow(
            original,
            radius=10
        )

        rmse, ssim = measure_quality(
            rolling,
            reference
        )

        row["rolling_rmse"] = rmse
        row["rolling_ssim"] = ssim

        print(
            f"Rolling-ball: "
            f"RMSE = {rmse:.2f}, "
            f"SSIM = {ssim:.4f}"
        )

        # Test morphological kernel sizes

        for kernel in kernel_sizes:

            corrected = morphological_correction(
                original,
                kernel
            )

            rmse, ssim = measure_quality(
                corrected,
                reference
            )

            row[f"kernel_{kernel}_rmse"] = rmse
            row[f"kernel_{kernel}_ssim"] = ssim

            print(
                f"Kernel {kernel}: "
                f"RMSE = {rmse:.2f}, "
                f"SSIM = {ssim:.4f}"
            )

        rows.append(row)

    # 4. Display validation results

    print("\nMORPHOLOGICAL VALIDATION RESULTS")

    print(
        f"{'Method':<28}"
        f"{'Mean RMSE':>12}"
        f"{'Mean SSIM':>12}"
    )

    for method, label in [
        ("original", "Original"),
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
            f"{label:<28}"
            f"{mean_rmse:>12.2f}"
            f"{mean_ssim:>12.4f}"
        )

    summary = []

    for kernel in kernel_sizes:

        mean_rmse = np.mean([
            row[f"kernel_{kernel}_rmse"]
            for row in rows
        ])

        mean_ssim = np.mean([
            row[f"kernel_{kernel}_ssim"]
            for row in rows
        ])

        summary.append({
            "kernel_size": kernel,
            "mean_rmse": mean_rmse,
            "mean_ssim": mean_ssim
        })

        label = f"Morphological K{kernel}"

        print(
            f"{label:<28}"
            f"{mean_rmse:>12.2f}"
            f"{mean_ssim:>12.4f}"
        )

    # 5. Select the best kernel using RMSE

    best = min(
        summary,
        key=lambda item: item["mean_rmse"]
    )

    print("\nBEST MORPHOLOGICAL SETTING")

    print(
        f"Kernel size: {best['kernel_size']}"
    )

    print(
        f"Mean RMSE: {best['mean_rmse']:.2f}"
    )

    print(
        f"Mean SSIM: {best['mean_ssim']:.4f}"
    )

    # 6. Save detailed results

    details_path = (
        project_folder
        / "morphological_validation_details.csv"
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

    # 7. Save summary results

    summary_path = (
        project_folder
        / "morphological_validation_results.csv"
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

    print("\nValidation completed successfully.")


if __name__ == "__main__":
    main()