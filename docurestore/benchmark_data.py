
from pathlib import Path

import pandas as pd


# ==========================================================
# PROJECT PATH
# ==========================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent


# ==========================================================
# EXPERIMENTAL DATA FILES
# ==========================================================

DATA_FILES = {
    "overall_summary":
        "standardised_benchmark/benchmark_summary.csv",

    "overall_details":
        "standardised_benchmark/benchmark_details.csv",

    "overall_comparison":
        "standardised_benchmark/scarb_comparison.csv",

    "roi_content":
        "extended_roi_evaluation/roi_content_summary.csv",

    "roi_document":
        "extended_roi_evaluation/roi_document_summary.csv",

    "roi_region":
        "extended_roi_evaluation/roi_summary.csv",

    "roi_category":
        "extended_roi_evaluation/roi_category_summary.csv",

    "roi_details":
        "extended_roi_evaluation/roi_details.csv",

    "roi_comparison":
        "extended_roi_evaluation/scarb_content_comparison.csv",

    "ocr_summary":
        "extended_ocr_results/extended_ocr_summary.csv",

    "ocr_details":
        "extended_ocr_results/extended_ocr_details.csv",

    "ocr_comparison":
        "extended_ocr_analysis/ocr_relative_improvement.csv",

    "ocr_paired":
        "extended_ocr_analysis/ocr_paired_comparison.csv",

    "ablation_full":
        "ablation_results/ablation_full_summary.csv",

    "ablation_roi":
        "ablation_results/ablation_roi_summary.csv",

    "ablation_content":
        "ablation_results/ablation_roi_content_summary.csv",

    "ablation_contributions":
        "ablation_analysis/component_contributions.csv",

    "severity_summary":
        "severity_analysis/severity_summary.csv",

    "severity_details":
        "severity_analysis/severity_details.csv",

    "stress_summary":
        "shadow_stress_analysis/stress_summary.csv",

    "stress_details":
        "shadow_stress_analysis/stress_details.csv",

    "visual_cases":
        "visual_comparison/selected_cases.csv",

    "roi_manifest":
        "roi_evaluation/graphics_roi_manifest.csv",
}


# ==========================================================
# REQUIRED CSV COLUMNS
# ==========================================================

REQUIRED_COLUMNS = {
    "overall_summary": [
        "method",
        "images",
        "mean_rmse",
        "mean_ssim",
        "mean_previous_processing_time",
    ],

    "roi_content": [
        "method",
        "mean_rmse",
        "mean_ssim",
        "content_count",
    ],

    "roi_document": [
        "method",
        "mean_rmse",
        "mean_ssim",
        "document_count",
    ],

    "roi_region": [
        "method",
        "mean_rmse",
        "mean_ssim",
        "roi_count",
    ],

    "roi_category": [
        "graphics_type",
        "method",
        "mean_rmse",
        "mean_ssim",
        "roi_count",
    ],

    "ocr_summary": [
        "method",
        "documents",
        "mean_cer_percent",
        "weighted_cer_percent",
    ],

    "ablation_full": [
        "method",
        "mean_rmse",
        "mean_ssim",
        "mean_time",
        "mean_coverage",
        "document_count",
    ],

    "ablation_roi": [
        "method",
        "mean_rmse",
        "mean_ssim",
        "roi_count",
    ],

    "ablation_content": [
        "method",
        "mean_rmse",
        "mean_ssim",
        "content_count",
    ],

    "severity_summary": [
        "severity",
        "image_count",
        "method",
        "mean_rmse",
        "mean_ssim",
    ],

    "stress_summary": [
        "shadow_level",
        "image_count",
        "method",
        "mean_rmse",
        "mean_ssim",
    ],

    "roi_manifest": [
        "filename",
        "roi_id",
        "graphics_type",
        "x1",
        "y1",
        "x2",
        "y2",
    ],
}


# ==========================================================
# METHOD NAME STANDARDISATION
# ==========================================================

METHOD_ORDER = [
    "Original",
    "Uniform Brightening",
    "Rolling-ball R10",
    "Morphological K11",
    "FSENet",
    "Proposed SCARB",
]


METHOD_ALIASES = {
    "original": "Original",

    "uniform": "Uniform Brightening",
    "uniform brightening": "Uniform Brightening",
    "uniform brightness": "Uniform Brightening",

    "rolling-ball": "Rolling-ball R10",
    "rolling ball": "Rolling-ball R10",
    "rolling-ball r10": "Rolling-ball R10",
    "standard rolling-ball": "Rolling-ball R10",
    "standard rolling-ball r10": "Rolling-ball R10",

    "morphological": "Morphological K11",
    "morphological k11": "Morphological K11",
    "morphological closing": "Morphological K11",

    "fsenet": "FSENet",

    "scarb": "Proposed SCARB",
    "proposed scarb": "Proposed SCARB",
    "selective": "Proposed SCARB",
    "selective content-aware": "Proposed SCARB",
    "selective content-aware rolling-ball":
        "Proposed SCARB",
    "selective content-aware rolling-ball correction":
        "Proposed SCARB",
}


METHOD_COLOURS = {
    "Original": "#94A3B8",
    "Uniform Brightening": "#F59E0B",
    "Rolling-ball R10": "#60A5FA",
    "Morphological K11": "#A78BFA",
    "FSENet": "#F472B6",
    "Proposed SCARB": "#34D399",
}


def normalise_method_name(value):
    """Convert experiment method names to display names."""

    if pd.isna(value):
        return value

    original_name = str(value).strip()
    lookup_name = original_name.lower()

    return METHOD_ALIASES.get(
        lookup_name,
        original_name,
    )


def standardise_methods(dataframe):
    """Standardise and order method names."""

    dataframe = dataframe.copy()

    if "method" not in dataframe.columns:
        return dataframe

    dataframe["method"] = dataframe["method"].apply(
        normalise_method_name
    )

    order_lookup = {
        method: index
        for index, method in enumerate(METHOD_ORDER)
    }

    dataframe["_method_order"] = (
        dataframe["method"]
        .map(order_lookup)
        .fillna(len(METHOD_ORDER))
    )

    dataframe = dataframe.sort_values(
        "_method_order",
        kind="stable",
    )

    dataframe = dataframe.drop(
        columns="_method_order"
    )

    return dataframe.reset_index(drop=True)


# ==========================================================
# CSV LOADING
# ==========================================================

def get_data_path(key):
    """Return the absolute path for a registered CSV."""

    if key not in DATA_FILES:
        raise KeyError(
            f"Unknown benchmark dataset: {key}"
        )

    return PROJECT_ROOT / DATA_FILES[key]


def load_dataset(key, standardise=True):
    """Load and validate a benchmark CSV file."""

    path = get_data_path(key)

    if not path.is_file():
        raise FileNotFoundError(
            f"Benchmark file not found: {path}"
        )

    dataframe = pd.read_csv(path)

    if dataframe.empty:
        raise ValueError(
            f"Benchmark file is empty: {path.name}"
        )

    dataframe.columns = (
        dataframe.columns.str.strip()
    )

    required = REQUIRED_COLUMNS.get(key, [])

    missing = [
        column
        for column in required
        if column not in dataframe.columns
    ]

    if missing:
        raise ValueError(
            f"{path.name} is missing columns: {missing}"
        )

    if standardise:
        dataframe = standardise_methods(dataframe)

    return dataframe


def safe_load_dataset(key, standardise=True):
    """Load a dataset without crashing the workspace."""

    try:
        dataframe = load_dataset(
            key,
            standardise=standardise,
        )

        return {
            "success": True,
            "data": dataframe,
            "error": None,
        }

    except Exception as error:
        return {
            "success": False,
            "data": pd.DataFrame(),
            "error": str(error),
        }


# ==========================================================
# RESEARCH GRAPH FILES
# ==========================================================

GRAPH_FILES = {
    "overall_rmse":
        "standardised_analysis/benchmark_mean_rmse.png",

    "overall_ssim":
        "standardised_analysis/benchmark_mean_ssim.png",

    "overall_time":
        "standardised_analysis/benchmark_processing_time.png",

    "overall_rmse_distribution":
        "standardised_analysis/benchmark_rmse_distribution.png",

    "overall_ssim_distribution":
        "standardised_analysis/benchmark_ssim_distribution.png",

    "overall_paired":
        "standardised_analysis/scarb_paired_comparison.png",

    "overall_improvement":
        "standardised_analysis/scarb_relative_rmse_improvement.png",

    "roi_rmse":
        "extended_roi_analysis/extended_roi_content_rmse.png",

    "roi_ssim":
        "extended_roi_analysis/extended_roi_content_ssim.png",

    "roi_category_rmse":
        "extended_roi_analysis/extended_roi_category_rmse.png",

    "roi_category_ssim":
        "extended_roi_analysis/extended_roi_category_ssim.png",

    "roi_region_rmse":
        "extended_roi_analysis/extended_roi_region_rmse.png",

    "roi_improvement":
        "extended_roi_analysis/extended_roi_relative_improvement.png",

    "roi_fsenet":
        "extended_roi_analysis/extended_roi_scarb_vs_fsenet.png",

    "ocr_mean":
        "extended_ocr_analysis/extended_ocr_mean_cer.png",

    "ocr_weighted":
        "extended_ocr_analysis/extended_ocr_weighted_cer.png",

    "ocr_document":
        "extended_ocr_analysis/extended_ocr_document_comparison.png",

    "ocr_fsenet":
        "extended_ocr_analysis/extended_ocr_scarb_vs_fsenet.png",

    "ocr_improvement":
        "extended_ocr_analysis/extended_ocr_relative_improvement.png",

    "ocr_paired":
        "extended_ocr_analysis/extended_ocr_paired_comparison.png",

    "ablation_rmse":
        "ablation_analysis/ablation_full_rmse.png",

    "ablation_ssim":
        "ablation_analysis/ablation_full_ssim.png",

    "ablation_roi_rmse":
        "ablation_analysis/ablation_roi_rmse.png",

    "ablation_roi_ssim":
        "ablation_analysis/ablation_roi_ssim.png",

    "ablation_time":
        "ablation_analysis/ablation_processing_time.png",

    "ablation_coverage":
        "ablation_analysis/ablation_mask_coverage.png",

    "ablation_contributions":
        "ablation_analysis/ablation_component_contributions.png",

    "severity_rmse":
        "severity_analysis/severity_rmse_comparison.png",

    "severity_ssim":
        "severity_analysis/severity_ssim_comparison.png",

    "stress_rmse":
        "shadow_stress_analysis/stress_rmse_comparison.png",

    "stress_ssim":
        "shadow_stress_analysis/stress_ssim_comparison.png",
}


VISUAL_FILES = {
    "best_case":
        "visual_comparison/best_case.png",

    "worst_case":
        "visual_comparison/worst_case.png",

    "typical_case":
        "visual_comparison/typical_case.png",

    "graphics_case":
        "visual_comparison/graphics_case.png",
}


def get_graph_path(key):
    """Return an existing research graph path."""

    if key not in GRAPH_FILES:
        return None

    path = PROJECT_ROOT / GRAPH_FILES[key]

    return path if path.is_file() else None


def get_visual_path(key):
    """Return an existing visual comparison path."""

    if key not in VISUAL_FILES:
        return None

    path = PROJECT_ROOT / VISUAL_FILES[key]

    return path if path.is_file() else None


# ==========================================================
# METRIC UTILITIES
# ==========================================================

def get_method_row(dataframe, method):
    """Find one method in an aggregated results table."""

    if "method" not in dataframe.columns:
        return None

    target = normalise_method_name(method)

    matching = dataframe[
        dataframe["method"].apply(
            normalise_method_name
        ) == target
    ]

    if matching.empty:
        return None

    if len(matching) != 1:
        raise ValueError(
            f"Expected one summary row for {target}, "
            f"found {len(matching)}."
        )

    return matching.iloc[0]


def relative_reduction(baseline, proposed):
    """
    Calculate relative reduction for metrics
    where lower values are better.

    Positive = improvement.
    Negative = deterioration.
    """

    if pd.isna(baseline) or pd.isna(proposed):
        return None

    baseline = float(baseline)
    proposed = float(proposed)

    if baseline <= 0:
        return None

    return (
        (baseline - proposed) / baseline
    ) * 100.0


def compare_methods(
    dataframe,
    metric,
    proposed="Proposed SCARB",
    baseline="Rolling-ball R10",
    lower_is_better=True,
):
    """Compare two methods using one summary metric."""

    proposed_row = get_method_row(
        dataframe,
        proposed,
    )

    baseline_row = get_method_row(
        dataframe,
        baseline,
    )

    if proposed_row is None or baseline_row is None:
        return None

    if metric not in dataframe.columns:
        return None

    proposed_value = proposed_row[metric]
    baseline_value = baseline_row[metric]

    if pd.isna(proposed_value) or pd.isna(baseline_value):
        return None

    proposed_value = float(proposed_value)
    baseline_value = float(baseline_value)

    if lower_is_better:
        improvement = relative_reduction(
            baseline_value,
            proposed_value,
        )

        absolute_improvement = (
            baseline_value - proposed_value
        )

    else:
        improvement = None

        absolute_improvement = (
            proposed_value - baseline_value
        )

    return {
        "proposed": normalise_method_name(proposed),
        "baseline": normalise_method_name(baseline),
        "metric": metric,
        "proposed_value": proposed_value,
        "baseline_value": baseline_value,
        "absolute_improvement": absolute_improvement,
        "relative_improvement_percent": improvement,
        "lower_is_better": lower_is_better,
    }


# ==========================================================
# BENCHMARK HEADLINE STATISTICS
# ==========================================================

def get_headline_statistics():
    """Read benchmark statistics from experiment files."""

    statistics = {
        "test_images": None,
        "evaluated_methods": None,
        "graphical_regions": None,
        "graphics_documents": None,
        "graphics_content_groups": None,
        "ocr_documents": None,
        "synthetic_shadow_images": None,
        "full_rmse_improvement": None,
        "graphics_rmse_improvement": None,
        "ocr_fsenet_improvement": None,
    }

    overall = safe_load_dataset("overall_summary")
    roi = safe_load_dataset("roi_region")
    roi_document = safe_load_dataset("roi_document")
    roi_content = safe_load_dataset("roi_content")
    ocr = safe_load_dataset("ocr_summary")
    stress = safe_load_dataset("stress_summary")

    if overall["success"]:
        df = overall["data"]

        statistics["test_images"] = int(
            df["images"].max()
        )

        statistics["evaluated_methods"] = int(
            df["method"].nunique()
        )

        comparison = compare_methods(
            df,
            "mean_rmse",
        )

        if comparison:
            statistics["full_rmse_improvement"] = (
                comparison["relative_improvement_percent"]
            )

    if roi["success"]:
        statistics["graphical_regions"] = int(
            roi["data"]["roi_count"].max()
        )

    if roi_document["success"]:
        statistics["graphics_documents"] = int(
            roi_document["data"]["document_count"].max()
        )

    if roi_content["success"]:
        df = roi_content["data"]

        statistics["graphics_content_groups"] = int(
            df["content_count"].max()
        )

        comparison = compare_methods(
            df,
            "mean_rmse",
        )

        if comparison:
            statistics["graphics_rmse_improvement"] = (
                comparison["relative_improvement_percent"]
            )

    if ocr["success"]:
        df = ocr["data"]

        statistics["ocr_documents"] = int(
            df["documents"].max()
        )

        comparison = compare_methods(
            df,
            "mean_cer_percent",
            baseline="FSENet",
        )

        if comparison:
            statistics["ocr_fsenet_improvement"] = (
                comparison["relative_improvement_percent"]
            )

    if stress["success"]:
        df = stress["data"]

        level_counts = df.groupby(
            "shadow_level"
        )["image_count"].max()

        statistics["synthetic_shadow_images"] = int(
            level_counts.sum()
        )

    return statistics


# ==========================================================
# FILE AVAILABILITY CHECK
# ==========================================================

def check_benchmark_files():
    """Check every registered experimental file."""

    records = []

    collections = [
        ("CSV", DATA_FILES),
        ("Research graph", GRAPH_FILES),
        ("Visual comparison", VISUAL_FILES),
    ]

    for file_type, collection in collections:

        for key, relative_path in collection.items():

            path = PROJECT_ROOT / relative_path

            exists = path.is_file()

            records.append({
                "key": key,
                "type": file_type,
                "path": relative_path,
                "available": exists,
                "size_bytes": (
                    path.stat().st_size
                    if exists
                    else 0
                ),
            })

    return pd.DataFrame(records)


def get_benchmark_availability():
    """Return a summary of registered file availability."""

    files = check_benchmark_files()

    total = len(files)

    available = int(
        files["available"].sum()
    )

    return {
        "total_files": total,
        "available_files": available,
        "missing_files": total - available,
        "all_available": available == total,
        "details": files,
    }


# ==========================================================
# CSV EXPORT
# ==========================================================

def dataframe_to_csv_bytes(dataframe):
    """Prepare a dataframe for CSV download."""

    return dataframe.to_csv(
        index=False
    ).encode("utf-8-sig")
