
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from skimage.metrics import structural_similarity


# =====================================================
# CONFIGURATION
# =====================================================

PROJECT = Path(__file__).resolve().parent

DATASET = (
    PROJECT / "data" / "clean_dataset" / "final_test"
)

GT_FOLDER = DATASET / "gt"
ORIGINAL_FOLDER = DATASET / "img"

CORRECTED_FOLDER = PROJECT / "expanded_corrected_images"

FSENET_FOLDER = (
    PROJECT / "fsenet_results" / "corrected_images"
)

MANIFEST = (
    PROJECT / "roi_evaluation"
    / "graphics_roi_manifest.csv"
)

PREVIOUS_DETAILS = (
    PROJECT / "roi_evaluation" / "roi_details.csv"
)

OUTPUT_FOLDER = PROJECT / "extended_roi_evaluation"

METHODS = {
    "Original": ORIGINAL_FOLDER,
    "Uniform": CORRECTED_FOLDER / "uniform",
    "Rolling-ball": CORRECTED_FOLDER / "rolling",
    "Morphological": CORRECTED_FOLDER / "morphological",
    "FSENet": FSENET_FOLDER,
    "SCARB": CORRECTED_FOLDER / "selective"
}

METHOD_ORDER = list(METHODS.keys())

CONTENT_GROUPS = {
    "13957.png": "learning_disabilities",
    "13959.png": "learning_disabilities"
}

EXPECTED_ROIS = 11
EXPECTED_DOCUMENTS = 7
EXPECTED_CONTENT_GROUPS = 6

TOLERANCE = 1e-6


# =====================================================
# IMAGE LOADING
# =====================================================

def load_image(path):

    if not path.is_file():

        raise FileNotFoundError(
            f"Image not found: {path}"
        )

    with Image.open(path) as image:

        return np.asarray(
            image.convert("L"),
            dtype=np.float64
        )


# =====================================================
# QUALITY METRICS
# =====================================================

def measure_quality(image, reference):

    if image.shape != reference.shape:

        raise ValueError(
            "Image and reference dimensions differ."
        )

    rmse = np.sqrt(
        np.mean((image - reference) ** 2)
    )

    ssim = structural_similarity(
        reference,
        image,
        data_range=255
    )

    return float(rmse), float(ssim)


# =====================================================
# SUMMARY FUNCTION
# =====================================================

def create_summary(data, count_column, count_name):

    summary = (
        data.groupby("method")
        .agg(
            mean_rmse=("rmse", "mean"),
            mean_ssim=("ssim", "mean"),
            count=(count_column, "count")
        )
        .reindex(METHOD_ORDER)
        .reset_index()
        .rename(columns={"count": count_name})
    )

    return summary


# =====================================================
# VERIFY PREVIOUS RESULTS
# =====================================================

def verify_previous_results(details):

    previous = pd.read_csv(PREVIOUS_DETAILS)

    current = details[
        details["method"] != "FSENet"
    ].copy()

    keys = [
        "filename",
        "roi_id",
        "method"
    ]

    merged = previous.merge(
        current,
        on=keys,
        suffixes=("_previous", "_current"),
        validate="one_to_one"
    )

    if len(merged) != 55:

        raise ValueError(
            "Previous ROI results do not match."
        )

    rmse_difference = np.max(
        np.abs(
            merged["rmse_previous"]
            - merged["rmse_current"]
        )
    )

    ssim_difference = np.max(
        np.abs(
            merged["ssim_previous"]
            - merged["ssim_current"]
        )
    )

    print("\n" + "=" * 65)
    print("PREVIOUS RESULTS VERIFICATION")
    print("=" * 65)

    print("Matching evaluations:", len(merged))

    print(
        f"Maximum RMSE difference: "
        f"{rmse_difference:.10f}"
    )

    print(
        f"Maximum SSIM difference: "
        f"{ssim_difference:.10f}"
    )

    if (
        rmse_difference > TOLERANCE
        or ssim_difference > TOLERANCE
    ):

        raise ValueError(
            "Previous metrics have changed. "
            "Check the corrected images."
        )

    print("Verification: PASSED")

    return pd.DataFrame([{
        "matching_evaluations": len(merged),
        "max_rmse_difference": rmse_difference,
        "max_ssim_difference": ssim_difference,
        "status": "PASSED"
    }])


# =====================================================
# PAIRED COMPARISON
# =====================================================

def compare_methods(data, unit_columns):

    comparisons = []

    scarb = data[
        data["method"] == "SCARB"
    ]

    for baseline in METHOD_ORDER:

        if baseline == "SCARB":
            continue

        other = data[
            data["method"] == baseline
        ]

        paired = scarb.merge(
            other,
            on=unit_columns,
            suffixes=("_scarb", "_baseline"),
            validate="one_to_one"
        )

        if len(paired) != len(scarb):

            raise ValueError(
                f"Incomplete comparison: {baseline}"
            )

        rmse_gain = (
            paired["rmse_baseline"]
            - paired["rmse_scarb"]
        )

        ssim_gain = (
            paired["ssim_scarb"]
            - paired["ssim_baseline"]
        )

        baseline_rmse = (
            paired["rmse_baseline"].mean()
        )

        scarb_rmse = (
            paired["rmse_scarb"].mean()
        )

        improvement = (
            100 * (baseline_rmse - scarb_rmse)
            / baseline_rmse
            if baseline_rmse != 0
            else float("nan")
        )

        comparisons.append({
            "baseline": baseline,
            "units": len(paired),

            "rmse_improvement_percent":
                improvement,

            "mean_ssim_gain":
                ssim_gain.mean(),

            "rmse_improved":
                int((rmse_gain > TOLERANCE).sum()),

            "rmse_unchanged":
                int(
                    (rmse_gain.abs() <= TOLERANCE)
                    .sum()
                ),

            "rmse_worse":
                int((rmse_gain < -TOLERANCE).sum()),

            "ssim_improved":
                int((ssim_gain > TOLERANCE).sum()),

            "ssim_unchanged":
                int(
                    (ssim_gain.abs() <= TOLERANCE)
                    .sum()
                ),

            "ssim_worse":
                int((ssim_gain < -TOLERANCE).sum())
        })

    return pd.DataFrame(comparisons)


# =====================================================
# MAIN EXPERIMENT
# =====================================================

def main():

    print("=" * 65)
    print("EXTENDED GRAPHICAL ROI EVALUATION")
    print("=" * 65)

    regions = pd.read_csv(MANIFEST)

    if len(regions) != EXPECTED_ROIS:

        raise ValueError(
            f"Expected {EXPECTED_ROIS} ROIs, "
            f"found {len(regions)}."
        )

    if regions["filename"].nunique() != EXPECTED_DOCUMENTS:

        raise ValueError(
            "Unexpected number of documents."
        )

    if regions.duplicated(
        ["filename", "roi_id"]
    ).any():

        raise ValueError(
            "Duplicate ROI identifiers found."
        )

    print("Documents:", EXPECTED_DOCUMENTS)
    print("Graphical regions:", EXPECTED_ROIS)
    print("Methods:", len(METHODS))
    print("Evaluation: 8-bit grayscale")

    results = []

    # =================================================
    # EVALUATE EVERY GRAPHICAL REGION
    # =================================================

    for index, region in enumerate(
        regions.to_dict("records"),
        start=1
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
                f"Invalid ROI: {filename}, {roi_id}"
            )

        reference_roi = reference[y1:y2, x1:x2]

        if min(reference_roi.shape) < 7:

            raise ValueError(
                "ROI too small for SSIM."
            )

        print("\n" + "-" * 65)

        print(
            f"[{index}/{EXPECTED_ROIS}] "
            f"{filename} | ROI {roi_id}"
        )

        print("Graphics type:", graphics_type)

        print(
            f"ROI size: {x2 - x1} x {y2 - y1}"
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

            image_roi = image[y1:y2, x1:x2]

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
                f"{method:<18}"
                f"RMSE: {rmse:8.4f} | "
                f"SSIM: {ssim:.4f}"
            )

    details = pd.DataFrame(results)

    if len(details) != 66:

        raise ValueError(
            "Expected 66 ROI evaluations."
        )

    verification = verify_previous_results(details)

    # =================================================
    # SUMMARY 1: REGION LEVEL
    # =================================================

    roi_summary = create_summary(
        details,
        "roi_id",
        "roi_count"
    )

    # =================================================
    # SUMMARY 2: DOCUMENT LEVEL
    # =================================================

    document_results = (
        details.groupby(
            [
                "filename",
                "content_group",
                "method"
            ],
            as_index=False
        )[["rmse", "ssim"]]
        .mean()
    )

    document_summary = create_summary(
        document_results,
        "filename",
        "document_count"
    )

    # =================================================
    # SUMMARY 3: CONTENT GROUP LEVEL
    # =================================================

    content_results = (
        document_results.groupby(
            ["content_group", "method"],
            as_index=False
        )[["rmse", "ssim"]]
        .mean()
    )

    if (
        content_results["content_group"].nunique()
        != EXPECTED_CONTENT_GROUPS
    ):

        raise ValueError(
            "Unexpected number of content groups."
        )

    content_summary = create_summary(
        content_results,
        "content_group",
        "content_count"
    )

    # =================================================
    # SUMMARY 4: GRAPHICS CATEGORY
    # =================================================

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

    # =================================================
    # SCARB PAIRED COMPARISONS
    # =================================================

    roi_comparison = compare_methods(
        details,
        ["filename", "roi_id"]
    )

    content_comparison = compare_methods(
        content_results,
        ["content_group"]
    )

    # =================================================
    # SAVE ALL RESULTS
    # =================================================

    OUTPUT_FOLDER.mkdir(
        parents=True,
        exist_ok=True
    )

    files = {
        "roi_details.csv": details,

        "roi_summary.csv": roi_summary,

        "roi_document_details.csv":
            document_results,

        "roi_document_summary.csv":
            document_summary,

        "roi_content_details.csv":
            content_results,

        "roi_content_summary.csv":
            content_summary,

        "roi_category_summary.csv":
            category_summary,

        "scarb_roi_comparison.csv":
            roi_comparison,

        "scarb_content_comparison.csv":
            content_comparison,

        "previous_results_verification.csv":
            verification
    }

    for filename, dataframe in files.items():

        dataframe.to_csv(
            OUTPUT_FOLDER / filename,
            index=False
        )

    # =================================================
    # DISPLAY FINAL RESULTS
    # =================================================

    summaries = [
        (
            "SUMMARY 1: REGION-LEVEL RESULTS",
            roi_summary
        ),
        (
            "SUMMARY 2: DOCUMENT-LEVEL RESULTS",
            document_summary
        ),
        (
            "SUMMARY 3: CONTENT-GROUP RESULTS",
            content_summary
        ),
        (
            "SUMMARY 4: GRAPHICS CATEGORY RESULTS",
            category_summary
        )
    ]

    for title, dataframe in summaries:

        print("\n" + "=" * 65)
        print(title)
        print("=" * 65)

        print(
            dataframe.round(4)
            .to_string(index=False)
        )

    # =================================================
    # SCARB COMPARISON
    # =================================================

    print("\n" + "=" * 65)
    print("SCARB CONTENT-GROUP COMPARISON")
    print("=" * 65)

    for _, row in content_comparison.iterrows():

        print(f"\nSCARB versus {row['baseline']}")

        print(
            f"RMSE improvement: "
            f"{row['rmse_improvement_percent']:+.2f}%"
        )

        print(
            f"SSIM gain: "
            f"{row['mean_ssim_gain']:+.4f}"
        )

        print(
            "RMSE improved / unchanged / worse:",
            int(row["rmse_improved"]),
            "/",
            int(row["rmse_unchanged"]),
            "/",
            int(row["rmse_worse"])
        )

        print(
            "SSIM improved / unchanged / worse:",
            int(row["ssim_improved"]),
            "/",
            int(row["ssim_unchanged"]),
            "/",
            int(row["ssim_worse"])
        )

    # =================================================
    # FSENET SPECIFIC COMPARISON
    # =================================================

    fsenet_roi = roi_comparison[
        roi_comparison["baseline"] == "FSENet"
    ]

    print("\n" + "=" * 65)
    print("SCARB VS FSENET: INDIVIDUAL ROI RESULTS")
    print("=" * 65)

    print(
        fsenet_roi.round(4)
        .to_string(index=False)
    )

    print("\n" + "=" * 65)
    print("EXTENDED ROI EVALUATION COMPLETED")
    print("=" * 65)

    print("Documents:", EXPECTED_DOCUMENTS)
    print("Known content groups:", EXPECTED_CONTENT_GROUPS)
    print("Graphical regions:", EXPECTED_ROIS)
    print("Methods:", len(METHODS))
    print("Total evaluations:", len(details))
    print("CSV files generated:", len(files))

    print("\nOutput folder:")
    print(OUTPUT_FOLDER)

    print("=" * 65)


if __name__ == "__main__":
    main()
