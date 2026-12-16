import csv
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from skimage.metrics import structural_similarity

PROJECT = Path(__file__).resolve().parent

GT_FOLDER = (
    PROJECT / "data" / "clean_dataset"
    / "final_test" / "gt"
)

ORIGINAL_FOLDER = (
    PROJECT / "data" / "clean_dataset"
    / "final_test" / "img"
)

CORRECTED_FOLDER = (
    PROJECT / "expanded_corrected_images"
)

OUTPUT_FOLDER = PROJECT / "roi_evaluation"

MANIFEST = (
    OUTPUT_FOLDER / "graphics_roi_manifest.csv"
)

METHODS = {
    "Original": ORIGINAL_FOLDER,
    "Uniform": CORRECTED_FOLDER / "uniform",
    "Rolling-ball": CORRECTED_FOLDER / "rolling",
    "Morphological": CORRECTED_FOLDER / "morphological",
    "SCARB": CORRECTED_FOLDER / "selective"
}

# Documents sharing the same underlying content
CONTENT_GROUPS = {
    "13957.png": "learning_disabilities",
    "13959.png": "learning_disabilities"
}


def load_image(path):

    if not path.exists():

        raise FileNotFoundError(
            f"Image not found: {path}"
        )

    with Image.open(path) as image:

        return np.asarray(
            image.convert("L"),
            dtype=np.float64
        )


def measure_quality(image, reference):

    rmse = np.sqrt(
        np.mean((image - reference) ** 2)
    )

    ssim = structural_similarity(
        reference,
        image,
        data_range=255
    )

    return float(rmse), float(ssim)


def main():

    OUTPUT_FOLDER.mkdir(exist_ok=True)

    if not MANIFEST.exists():

        raise FileNotFoundError(
            f"ROI manifest not found: {MANIFEST}"
        )

    with MANIFEST.open(
        "r",
        encoding="utf-8"
    ) as file:

        regions = list(csv.DictReader(file))

    if len(regions) != 11:

        raise ValueError(
            f"Expected 11 ROIs. "
            f"Found {len(regions)}."
        )

    results = []

    print("GRAPHICAL ROI PERFORMANCE EVALUATION")
    print(f"Total ROIs: {len(regions)}")
    print(f"Methods: {len(METHODS)}")

    for index, region in enumerate(
        regions, start=1
    ):

        filename = region["filename"]
        roi_id = int(region["roi_id"])
        graphics_type = region["graphics_type"]

        content_group = CONTENT_GROUPS.get(
            filename,
            filename
        )

        x1 = int(region["x1"])
        y1 = int(region["y1"])
        x2 = int(region["x2"])
        y2 = int(region["y2"])

        reference = load_image(
            GT_FOLDER / filename
        )

        height, width = reference.shape

        if not (
            0 <= x1 < x2 <= width
            and 0 <= y1 < y2 <= height
        ):

            raise ValueError(
                f"Invalid coordinates: "
                f"{filename}, ROI {roi_id}"
            )

        reference_roi = reference[
            y1:y2,
            x1:x2
        ]

        if min(reference_roi.shape) < 7:

            raise ValueError(
                f"ROI too small for SSIM: "
                f"{filename}, ROI {roi_id}"
            )

        print("\n" + "=" * 55)

        print(
            f"Region {index}/{len(regions)}: "
            f"{filename} | ROI {roi_id}"
        )

        print(f"Content type: {graphics_type}")

        print(
            f"ROI size: "
            f"{x2 - x1} x {y2 - y1}"
        )

        for method, folder in METHODS.items():

            image = load_image(
                folder / filename
            )

            if image.shape != reference.shape:

                raise ValueError(
                    f"Image size mismatch: "
                    f"{method}, {filename}"
                )

            image_roi = image[
                y1:y2,
                x1:x2
            ]

            rmse, ssim = measure_quality(
                image_roi,
                reference_roi
            )

            results.append({
                "filename": filename,
                "content_group": content_group,
                "roi_id": roi_id,
                "graphics_type": graphics_type,
                "method": method,
                "roi_width": x2 - x1,
                "roi_height": y2 - y1,
                "roi_area": (
                    (x2 - x1) * (y2 - y1)
                ),
                "rmse": rmse,
                "ssim": ssim
            })

            print(
                f"{method:<16} "
                f"RMSE: {rmse:>8.4f} | "
                f"SSIM: {ssim:.4f}"
            )

    details = pd.DataFrame(results)

    details.to_csv(
        OUTPUT_FOLDER / "roi_details.csv",
        index=False
    )

    method_order = list(METHODS.keys())

    # Summary 1: Every ROI receives equal weight
    roi_summary = (
        details.groupby("method")
        .agg(
            mean_rmse=("rmse", "mean"),
            mean_ssim=("ssim", "mean"),
            roi_count=("roi_id", "count")
        )
        .reindex(method_order)
        .reset_index()
    )

    roi_summary.to_csv(
        OUTPUT_FOLDER / "roi_summary.csv",
        index=False
    )

    # Summary 2: Every document receives equal weight
    document_results = (
        details.groupby(
            [
                "filename",
                "content_group",
                "graphics_type",
                "method"
            ],
            as_index=False
        )[["rmse", "ssim"]]
        .mean()
    )

    document_results.to_csv(
        OUTPUT_FOLDER / "roi_document_details.csv",
        index=False
    )

    document_summary = (
        document_results.groupby("method")
        .agg(
            mean_rmse=("rmse", "mean"),
            mean_ssim=("ssim", "mean"),
            document_count=("filename", "count")
        )
        .reindex(method_order)
        .reset_index()
    )

    document_summary.to_csv(
        OUTPUT_FOLDER / "roi_document_summary.csv",
        index=False
    )

    # Summary 3: Group known document variants
    content_results = (
        document_results.groupby(
            ["content_group", "method"],
            as_index=False
        )[["rmse", "ssim"]]
        .mean()
    )

    content_summary = (
        content_results.groupby("method")
        .agg(
            mean_rmse=("rmse", "mean"),
            mean_ssim=("ssim", "mean"),
            content_count=("content_group", "count")
        )
        .reindex(method_order)
        .reset_index()
    )

    content_summary.to_csv(
        OUTPUT_FOLDER / "roi_content_summary.csv",
        index=False
    )

    # Summary 4: Compare different content types
    category_summary = (
        details.groupby(
            ["graphics_type", "method"]
        )
        .agg(
            mean_rmse=("rmse", "mean"),
            mean_ssim=("ssim", "mean"),
            roi_count=("roi_id", "count")
        )
        .reset_index()
    )

    category_summary.to_csv(
        OUTPUT_FOLDER / "roi_category_summary.csv",
        index=False
    )

    # Display results
    print("\n" + "=" * 65)
    print("SUMMARY 1: REGION-LEVEL RESULTS")
    print("=" * 65)

    print(
        roi_summary.round(4)
        .to_string(index=False)
    )

    print("\n" + "=" * 65)
    print("SUMMARY 2: DOCUMENT-LEVEL RESULTS")
    print("=" * 65)

    print(
        document_summary.round(4)
        .to_string(index=False)
    )

    print("\n" + "=" * 65)
    print("SUMMARY 3: CONTENT-GROUP RESULTS")
    print("=" * 65)

    print(
        content_summary.round(4)
        .to_string(index=False)
    )

    print("\n" + "=" * 65)
    print("SUMMARY 4: RESULTS BY CONTENT TYPE")
    print("=" * 65)

    print(
        category_summary.round(4)
        .to_string(index=False)
    )

    # Compare SCARB against existing methods
    summary = content_summary.set_index("method")

    scarb_rmse = summary.loc[
        "SCARB", "mean_rmse"
    ]

    scarb_ssim = summary.loc[
        "SCARB", "mean_ssim"
    ]

    print("\n" + "=" * 65)
    print("SCARB PERFORMANCE COMPARISON")
    print("=" * 65)

    for baseline in [
        "Original",
        "Uniform",
        "Rolling-ball",
        "Morphological"
    ]:

        baseline_rmse = summary.loc[
            baseline, "mean_rmse"
        ]

        baseline_ssim = summary.loc[
            baseline, "mean_ssim"
        ]

        improvement = (
            (baseline_rmse - scarb_rmse)
            / baseline_rmse * 100
            if baseline_rmse != 0
            else float("nan")
        )

        ssim_change = (
            scarb_ssim - baseline_ssim
        )

        print(f"\nSCARB vs {baseline}")

        print(
            f"RMSE improvement: "
            f"{improvement:+.2f}%"
        )

        print(
            f"SSIM change: "
            f"{ssim_change:+.4f}"
        )

    print("\n" + "=" * 65)

    print(
        f"Total evaluations: {len(details)}"
    )

    print(
        f"Documents: "
        f"{details['filename'].nunique()}"
    )

    print(
        f"Known content groups: "
        f"{details['content_group'].nunique()}"
    )

    print(f"Output folder: {OUTPUT_FOLDER}")

    print(
        "\nGraphical ROI evaluation "
        "completed successfully."
    )


if __name__ == "__main__":
    main()