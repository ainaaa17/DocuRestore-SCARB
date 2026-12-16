
from docurestore.benchmark_data import (
    PROJECT_ROOT,
    DATA_FILES,
    GRAPH_FILES,
    VISUAL_FILES,
    METHOD_ORDER,
    load_dataset,
    safe_load_dataset,
    get_graph_path,
    get_visual_path,
    get_headline_statistics,
    get_benchmark_availability,
    compare_methods,
    relative_reduction,
    dataframe_to_csv_bytes,
)


passed = 0
failed = 0


def check(condition, description):
    global passed, failed

    if condition:
        passed += 1
        print(f"[PASS] {description}")

    else:
        failed += 1
        print(f"[FAIL] {description}")


print("=" * 70)
print("DOCURESTORE BENCHMARK DATA LOADER TEST")
print("=" * 70)

print(f"\nProject root: {PROJECT_ROOT}")


# ==========================================================
# TEST 1: FILE AVAILABILITY
# ==========================================================

print("\nTEST 1: FILE AVAILABILITY")
print("-" * 70)

availability = get_benchmark_availability()

print(
    f"Total registered files: "
    f"{availability['total_files']}"
)

print(
    f"Available files: "
    f"{availability['available_files']}"
)

print(
    f"Missing files: "
    f"{availability['missing_files']}"
)

check(
    availability["all_available"],
    "All registered benchmark files are available",
)

if not availability["all_available"]:

    missing = availability["details"]

    missing = missing[
        ~missing["available"]
    ]

    print(missing.to_string(index=False))


# ==========================================================
# TEST 2: CSV LOADING
# ==========================================================

print("\nTEST 2: CSV LOADING")
print("-" * 70)

for key in DATA_FILES:

    result = safe_load_dataset(key)

    check(
        result["success"],
        f"Load {key}",
    )

    if result["success"]:

        dataframe = result["data"]

        print(
            f"       Rows: {len(dataframe)} | "
            f"Columns: {len(dataframe.columns)}"
        )

    else:
        print(f"       Error: {result['error']}")


# ==========================================================
# TEST 3: METHOD STANDARDISATION
# ==========================================================

print("\nTEST 3: METHOD STANDARDISATION")
print("-" * 70)

overall = load_dataset("overall_summary")

print(
    overall.to_string(index=False)
)

check(
    overall["method"].tolist() == METHOD_ORDER,
    "Overall method names and order are correct",
)

roi = load_dataset("roi_content")

print("\nGraphical content summary:")

print(
    roi.to_string(index=False)
)

check(
    roi["method"].tolist() == METHOD_ORDER,
    "Graphical ROI method names are correct",
)

ocr = load_dataset("ocr_summary")

print("\nOCR summary:")

print(
    ocr.to_string(index=False)
)

check(
    ocr["method"].tolist() == METHOD_ORDER,
    "OCR method names are correct",
)


# ==========================================================
# TEST 4: HEADLINE STATISTICS
# ==========================================================

print("\nTEST 4: HEADLINE STATISTICS")
print("-" * 70)

statistics = get_headline_statistics()

for key, value in statistics.items():

    if isinstance(value, float):
        print(f"{key}: {value:.4f}")

    else:
        print(f"{key}: {value}")

check(
    statistics["test_images"] == 37,
    "37 clean test images",
)

check(
    statistics["evaluated_methods"] == 6,
    "6 evaluated approaches",
)

check(
    statistics["graphical_regions"] == 11,
    "11 graphical regions",
)

check(
    statistics["graphics_documents"] == 7,
    "7 graphical documents",
)

check(
    statistics["graphics_content_groups"] == 6,
    "6 graphical content groups",
)

check(
    statistics["ocr_documents"] == 8,
    "8 OCR evaluation documents",
)

check(
    statistics["synthetic_shadow_images"] == 30,
    "30 synthetic shadow images",
)


# ==========================================================
# TEST 5: METHOD COMPARISONS
# ==========================================================

print("\nTEST 5: METHOD COMPARISONS")
print("-" * 70)

comparisons = [
    (
        "Overall RMSE: SCARB vs Rolling-ball",
        overall,
        "mean_rmse",
        "Rolling-ball R10",
    ),

    (
        "Overall RMSE: SCARB vs Morphological",
        overall,
        "mean_rmse",
        "Morphological K11",
    ),

    (
        "Overall RMSE: SCARB vs FSENet",
        overall,
        "mean_rmse",
        "FSENet",
    ),

    (
        "Graphical RMSE: SCARB vs Rolling-ball",
        roi,
        "mean_rmse",
        "Rolling-ball R10",
    ),

    (
        "Graphical RMSE: SCARB vs FSENet",
        roi,
        "mean_rmse",
        "FSENet",
    ),

    (
        "OCR CER: SCARB vs FSENet",
        ocr,
        "mean_cer_percent",
        "FSENet",
    ),
]

for title, dataframe, metric, baseline in comparisons:

    result = compare_methods(
        dataframe,
        metric,
        baseline=baseline,
    )

    check(
        result is not None,
        title,
    )

    if result:

        print(
            f"       Baseline: "
            f"{result['baseline_value']:.4f}"
        )

        print(
            f"       SCARB: "
            f"{result['proposed_value']:.4f}"
        )

        improvement = result[
            "relative_improvement_percent"
        ]

        if improvement is not None:
            print(
                f"       Relative improvement: "
                f"{improvement:+.2f}%"
            )


# ==========================================================
# TEST 6: GRAPH AND VISUAL FILES
# ==========================================================

print("\nTEST 6: GRAPH AND VISUAL FILES")
print("-" * 70)

check(
    all(
        get_graph_path(key) is not None
        for key in GRAPH_FILES
    ),
    f"All {len(GRAPH_FILES)} research graphs are available",
)

check(
    all(
        get_visual_path(key) is not None
        for key in VISUAL_FILES
    ),
    f"All {len(VISUAL_FILES)} visual comparisons are available",
)


# ==========================================================
# TEST 7: ERROR HANDLING AND EXPORT
# ==========================================================

print("\nTEST 7: ERROR HANDLING AND EXPORT")
print("-" * 70)

invalid = safe_load_dataset(
    "nonexistent_dataset"
)

check(
    not invalid["success"],
    "Invalid dataset handled safely",
)

check(
    get_graph_path("invalid_graph") is None,
    "Invalid graph handled safely",
)

check(
    get_visual_path("invalid_visual") is None,
    "Invalid visual comparison handled safely",
)

check(
    relative_reduction(0, 5) is None,
    "Division by zero prevented",
)

check(
    relative_reduction(10, 8) == 20.0,
    "Positive improvement calculated correctly",
)

check(
    relative_reduction(10, 12) == -20.0,
    "Negative improvement calculated correctly",
)

csv_bytes = dataframe_to_csv_bytes(overall)

check(
    isinstance(csv_bytes, bytes)
    and len(csv_bytes) > 0,
    "CSV export generated successfully",
)


# ==========================================================
# FINAL TEST SUMMARY
# ==========================================================

print("\n" + "=" * 70)
print("FINAL TEST SUMMARY")
print("=" * 70)

print(f"Passed: {passed}")
print(f"Failed: {failed}")
print(f"Total:  {passed + failed}")

if failed == 0:

    print(
        "\nALL BENCHMARK DATA LOADER TESTS PASSED."
    )

else:

    print(
        "\nSOME TESTS FAILED. REVIEW THE OUTPUT."
    )

    raise SystemExit(1)
