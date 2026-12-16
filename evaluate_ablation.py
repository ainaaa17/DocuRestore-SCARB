import csv
import time
from pathlib import Path

import numpy as np
import pandas as pd

from PIL import Image
from scipy import ndimage as ndi
from skimage.filters import sobel
from skimage.measure import regionprops

from selective_content_aware import (
    correct_shadow,
    detect_graphics,
    selective_correction,
    measure_quality
)


# ==========================================
# 1. Project settings
# ==========================================

PROJECT = Path(__file__).resolve().parent

DATASET = (
    PROJECT / "data" / "clean_dataset"
    / "final_test"
)

OUTPUT = PROJECT / "ablation_results"

ROI_MANIFEST = (
    PROJECT / "roi_evaluation"
    / "graphics_roi_manifest.csv"
)

RADIUS = 10
MIN_THICKNESS = 30
PROTECTION = 0.50

METHODS = [
    "A - Rolling-ball",
    "B - Without selective filters",
    "C - Without thickness filtering",
    "D - Without shape filtering",
    "E - Without mask smoothing",
    "F - Full SCARB"
]

CONTENT_GROUPS = {
    "13957.png": "learning_disabilities",
    "13959.png": "learning_disabilities"
}


# ==========================================
# 2. Configurable graphics detection
# ==========================================

def detect_graphics_ablation(
        pixels,
        use_thickness=True,
        use_shape=True,
        use_smoothing=True
):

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

    filled = ndi.binary_fill_holes(
        connected
    )

    labels, count = ndi.label(filled)

    minimum_area = max(
        500,
        int(pixels.size * 0.001)
    )

    graphics_mask = np.zeros(
        pixels.shape,
        dtype=bool
    )

    for region in regionprops(labels):

        # Minimum area filtering remains fixed
        if region.area < minimum_area:
            continue

        min_row, min_col, max_row, max_col = (
            region.bbox
        )

        height = max_row - min_row
        width = max_col - min_col

        # Component 1: Bounding box thickness
        if use_thickness:

            if min(height, width) < MIN_THICKNESS:
                continue

        # Component 2: Shape filtering
        if use_shape:

            aspect_ratio = (
                max(height, width)
                / max(min(height, width), 1)
            )

            if aspect_ratio > 30:
                continue

            if region.extent < 0.30:
                continue

        # Component 3: Actual region thickness
        if use_thickness:

            region_image = np.pad(
                region.image,
                1,
                constant_values=False
            )

            distance = (
                ndi.distance_transform_edt(
                    region_image
                )
            )

            thickness = 2 * np.max(distance)

            if thickness < MIN_THICKNESS:
                continue

        graphics_mask[
            min_row:max_row,
            min_col:max_col
        ] |= region.image

    graphics_mask = graphics_mask.astype(
        np.float32
    )

    # Component 4: Soft mask smoothing
    if use_smoothing:

        graphics_mask = ndi.gaussian_filter(
            graphics_mask,
            sigma=3
        )

    return np.clip(graphics_mask, 0, 1)


# ==========================================
# 3. Apply ablation configurations
# ==========================================

def apply_method(original, method):

    start = time.perf_counter()

    rolling = correct_shadow(
        original,
        radius=RADIUS
    )

    if method == METHODS[0]:

        corrected = rolling
        coverage = 0.0

    else:

        if method == METHODS[1]:

            mask = detect_graphics_ablation(
                original,
                use_thickness=False,
                use_shape=False,
                use_smoothing=True
            )

        elif method == METHODS[2]:

            mask = detect_graphics_ablation(
                original,
                use_thickness=False,
                use_shape=True,
                use_smoothing=True
            )

        elif method == METHODS[3]:

            mask = detect_graphics_ablation(
                original,
                use_thickness=True,
                use_shape=False,
                use_smoothing=True
            )

        elif method == METHODS[4]:

            mask = detect_graphics_ablation(
                original,
                use_thickness=True,
                use_shape=True,
                use_smoothing=False
            )

        elif method == METHODS[5]:

            # Use the original SCARB implementation
            mask = detect_graphics(
                original,
                MIN_THICKNESS
            )

        else:

            raise ValueError(
                f"Unknown method: {method}"
            )

        corrected = selective_correction(
            original,
            rolling,
            mask,
            PROTECTION
        )

        coverage = float(
            np.mean(mask) * 100
        )

    elapsed = time.perf_counter() - start

    return corrected, coverage, elapsed


# ==========================================
# 4. Load images
# ==========================================

def load_image(path, dtype):

    with Image.open(path) as image:

        return np.asarray(
            image.convert("L"),
            dtype=dtype
        )


# ==========================================
# 5. Load graphical ROI coordinates
# ==========================================

def load_rois():

    with ROI_MANIFEST.open(
        "r",
        encoding="utf-8"
    ) as file:

        regions = list(
            csv.DictReader(file)
        )

    if len(regions) != 11:

        raise ValueError(
            f"Expected 11 ROIs. "
            f"Found {len(regions)}."
        )

    grouped = {}

    for region in regions:

        filename = region["filename"]

        grouped.setdefault(
            filename, []
        ).append(region)

    return grouped


# ==========================================
# 6. Main experiment
# ==========================================

def main():

    OUTPUT.mkdir(exist_ok=True)

    image_paths = sorted(
        (DATASET / "img").glob("*.png")
    )

    if len(image_paths) != 37:

        raise ValueError(
            f"Expected 37 images. "
            f"Found {len(image_paths)}."
        )

    rois = load_rois()

    full_results = []
    roi_results = []

    print("SCARB ABLATION STUDY")

    print(f"Documents: {len(image_paths)}")
    print(f"Configurations: {len(METHODS)}")

    print(f"Rolling-ball radius: {RADIUS}")
    print(f"Minimum thickness: {MIN_THICKNESS}")
    print(f"Protection strength: {PROTECTION}")

    # ======================================
    # Process every document
    # ======================================

    for index, path in enumerate(
        image_paths,
        start=1
    ):

        print("\n" + "=" * 65)

        print(
            f"Document {index}/37: {path.name}",
            flush=True
        )

        original = load_image(
            path,
            np.float32
        )

        reference = load_image(
            DATASET / "gt" / path.name,
            np.float64
        )

        if original.shape != reference.shape:

            raise ValueError(
                f"Dimension mismatch: {path.name}"
            )

        # Verify that the configurable detector
        # reproduces the original SCARB mask

        original_mask = detect_graphics(
            original,
            MIN_THICKNESS
        )

        reconstructed_mask = (
            detect_graphics_ablation(
                original,
                use_thickness=True,
                use_shape=True,
                use_smoothing=True
            )
        )

        np.testing.assert_allclose(
            original_mask,
            reconstructed_mask,
            rtol=0,
            atol=0,
            err_msg=(
                f"Mask verification failed: "
                f"{path.name}"
            )
        )

        print("SCARB mask verification: PASSED")

        for method in METHODS:

            corrected, coverage, elapsed = (
                apply_method(
                    original,
                    method
                )
            )

            # Full-document evaluation
            rmse, ssim = measure_quality(
                corrected,
                reference
            )

            full_results.append({
                "filename": path.name,
                "method": method,
                "rmse": float(rmse),
                "ssim": float(ssim),
                "time_seconds": elapsed,
                "mask_coverage": coverage
            })

            print(
                f"{method:<32} "
                f"RMSE: {rmse:7.3f} | "
                f"SSIM: {ssim:.4f} | "
                f"Time: {elapsed:.3f}s",
                flush=True
            )

            # Graphical ROI evaluation
            for region in rois.get(
                path.name, []
            ):

                x1 = int(region["x1"])
                y1 = int(region["y1"])
                x2 = int(region["x2"])
                y2 = int(region["y2"])

                height, width = reference.shape

                if not (
                    0 <= x1 < x2 <= width
                    and 0 <= y1 < y2 <= height
                ):

                    raise ValueError(
                        f"Invalid ROI: {path.name}"
                    )

                corrected_roi = corrected[
                    y1:y2,
                    x1:x2
                ]

                reference_roi = reference[
                    y1:y2,
                    x1:x2
                ]

                roi_rmse, roi_ssim = (
                    measure_quality(
                        corrected_roi,
                        reference_roi
                    )
                )

                roi_results.append({
                    "filename": path.name,
                    "content_group": (
                        CONTENT_GROUPS.get(
                            path.name,
                            path.name
                        )
                    ),
                    "roi_id": int(
                        region["roi_id"]
                    ),
                    "graphics_type": (
                        region["graphics_type"]
                    ),
                    "method": method,
                    "rmse": float(roi_rmse),
                    "ssim": float(roi_ssim)
                })

    # ======================================
    # 7. Save detailed results
    # ======================================

    full_df = pd.DataFrame(full_results)
    roi_df = pd.DataFrame(roi_results)

    assert len(full_df) == 37 * 6
    assert len(roi_df) == 11 * 6

    full_df.to_csv(
        OUTPUT / "ablation_full_details.csv",
        index=False
    )

    roi_df.to_csv(
        OUTPUT / "ablation_roi_details.csv",
        index=False
    )

    # ======================================
    # 8. Full-document summary
    # ======================================

    full_summary = (
        full_df.groupby("method")
        .agg(
            mean_rmse=("rmse", "mean"),
            mean_ssim=("ssim", "mean"),
            mean_time=("time_seconds", "mean"),
            mean_coverage=("mask_coverage", "mean"),
            document_count=("filename", "count")
        )
        .reindex(METHODS)
        .reset_index()
    )

    full_summary.to_csv(
        OUTPUT / "ablation_full_summary.csv",
        index=False
    )

    # ======================================
    # 9. Region-level summary
    # ======================================

    roi_summary = (
        roi_df.groupby("method")
        .agg(
            mean_rmse=("rmse", "mean"),
            mean_ssim=("ssim", "mean"),
            roi_count=("roi_id", "count")
        )
        .reindex(METHODS)
        .reset_index()
    )

    roi_summary.to_csv(
        OUTPUT / "ablation_roi_summary.csv",
        index=False
    )

    # ======================================
    # 10. Content-group ROI summary
    # ======================================

    document_results = (
        roi_df.groupby(
            [
                "filename",
                "content_group",
                "method"
            ],
            as_index=False
        )[["rmse", "ssim"]]
        .mean()
    )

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
        .reindex(METHODS)
        .reset_index()
    )

    content_summary.to_csv(
        OUTPUT / "ablation_roi_content_summary.csv",
        index=False
    )

    # ======================================
    # 11. Display summaries
    # ======================================

    print("\n" + "=" * 75)
    print("FULL-DOCUMENT ABLATION RESULTS")
    print("=" * 75)

    print(
        full_summary.round(4)
        .to_string(index=False)
    )

    print("\n" + "=" * 75)
    print("REGION-LEVEL ABLATION RESULTS")
    print("=" * 75)

    print(
        roi_summary.round(4)
        .to_string(index=False)
    )

    print("\n" + "=" * 75)
    print("CONTENT-GROUP ROI ABLATION RESULTS")
    print("=" * 75)

    print(
        content_summary.round(4)
        .to_string(index=False)
    )

    # ======================================
    # 12. Compare components against SCARB
    # ======================================

    full = full_summary.set_index("method")

    roi = content_summary.set_index("method")

    scarb = METHODS[5]

    print("\n" + "=" * 75)
    print("COMPONENT CONTRIBUTION ANALYSIS")
    print("=" * 75)

    for method in METHODS[:-1]:

        full_gain = (
            (
                full.loc[method, "mean_rmse"]
                - full.loc[scarb, "mean_rmse"]
            )
            / full.loc[method, "mean_rmse"]
            * 100
        )

        roi_gain = (
            (
                roi.loc[method, "mean_rmse"]
                - roi.loc[scarb, "mean_rmse"]
            )
            / roi.loc[method, "mean_rmse"]
            * 100
        )

        print(f"\nFull SCARB vs {method}")

        print(
            f"Full-document RMSE improvement: "
            f"{full_gain:+.2f}%"
        )

        print(
            f"Graphical ROI RMSE improvement: "
            f"{roi_gain:+.2f}%"
        )

    print("\n" + "=" * 75)

    print(
        f"Full-document evaluations: "
        f"{len(full_df)}"
    )

    print(
        f"Graphical ROI evaluations: "
        f"{len(roi_df)}"
    )

    print(f"Output folder: {OUTPUT}")

    print("\nAblation study completed successfully.")


if __name__ == "__main__":
    main()