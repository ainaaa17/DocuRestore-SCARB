
import csv
from pathlib import Path

import numpy as np
from PIL import Image
from skimage.metrics import structural_similarity


# =====================================================
# CONFIGURATION
# =====================================================

BASE_DIR = Path(__file__).resolve().parent

DATASET_DIR = (
    BASE_DIR / "data" / "clean_dataset" / "final_test"
)

INPUT_DIR = DATASET_DIR / "img"
GT_DIR = DATASET_DIR / "gt"

EXPANDED_DIR = BASE_DIR / "expanded_corrected_images"

FSENET_DIR = (
    BASE_DIR / "fsenet_results" / "corrected_images"
)

RESULT_DIR = BASE_DIR / "standardised_benchmark"

EXPECTED_IMAGES = 37

METHODS = {
    "Original": INPUT_DIR,
    "Uniform brightening": EXPANDED_DIR / "uniform",
    "Rolling-ball": EXPANDED_DIR / "rolling",
    "Morphological": EXPANDED_DIR / "morphological",
    "FSENet": FSENET_DIR,
    "SCARB": EXPANDED_DIR / "selective"
}


# =====================================================
# QUALITY METRICS
# =====================================================

def load_grayscale(path):

    with Image.open(path) as image:

        return np.array(
            image.convert("L"),
            dtype=np.float64
        )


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
# CSV FUNCTIONS
# =====================================================

def read_csv(path):

    with open(
        path,
        "r",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        return list(csv.DictReader(file))


def save_csv(path, rows):

    if not rows:
        return

    with open(
        path,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0].keys())
        )

        writer.writeheader()
        writer.writerows(rows)


# =====================================================
# LOAD PREVIOUS PROCESSING TIMES
# =====================================================

def load_processing_times():

    classical_rows = read_csv(
        BASE_DIR / "clean_final_test_details.csv"
    )

    fsenet_rows = read_csv(
        BASE_DIR
        / "fsenet_results"
        / "fsenet_details.csv"
    )

    classical = {
        row["filename"]: row
        for row in classical_rows
    }

    fsenet = {
        row["filename"]: row
        for row in fsenet_rows
    }

    return classical, fsenet


def get_processing_time(
    method,
    filename,
    classical,
    fsenet
):

    if method == "FSENet":

        return float(
            fsenet[filename]["processing_time"]
        )

    columns = {
        "Original": "original_time",
        "Uniform brightening": "uniform_time",
        "Rolling-ball": "rolling_time",
        "Morphological": "morphological_time",
        "SCARB": "selective_time"
    }

    return float(
        classical[filename][columns[method]]
    )


# =====================================================
# MAIN EVALUATION
# =====================================================

def main():

    print("=" * 70)
    print("STANDARDISED SHADOW REMOVAL BENCHMARK")
    print("=" * 70)

    image_paths = sorted(
        INPUT_DIR.glob("*.png")
    )

    filenames = [
        path.name for path in image_paths
    ]

    if len(filenames) != EXPECTED_IMAGES:

        raise ValueError(
            f"Expected {EXPECTED_IMAGES} documents, "
            f"found {len(filenames)}."
        )

    classical, fsenet = load_processing_times()

    if set(filenames) != set(classical):

        raise ValueError(
            "Classical CSV filenames do not match dataset."
        )

    if set(filenames) != set(fsenet):

        raise ValueError(
            "FSENet CSV filenames do not match dataset."
        )

    print("Dataset:", len(filenames), "documents")
    print("Methods:", len(METHODS))
    print("Evaluation: 8-bit grayscale")
    print("Data range: 0-255")

    print("\nChecking all required images...")

    for filename in filenames:

        reference_path = GT_DIR / filename

        if not reference_path.is_file():

            raise FileNotFoundError(reference_path)

        for method, folder in METHODS.items():

            image_path = folder / filename

            if not image_path.is_file():

                raise FileNotFoundError(
                    f"{method}: {image_path}"
                )

    print("All required images found.")

    RESULT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    details = []

    for index, filename in enumerate(
        filenames,
        start=1
    ):

        print("\n" + "-" * 70)

        print(
            f"[{index}/{len(filenames)}] "
            f"{filename}"
        )

        reference = load_grayscale(
            GT_DIR / filename
        )

        for method, folder in METHODS.items():

            image = load_grayscale(
                folder / filename
            )

            rmse, ssim = measure_quality(
                image,
                reference
            )

            processing_time = get_processing_time(
                method,
                filename,
                classical,
                fsenet
            )

            details.append({
                "filename": filename,
                "method": method,
                "rmse": rmse,
                "ssim": ssim,
                "previous_processing_time":
                    processing_time
            })

            print(
                f"{method:<22} "
                f"RMSE: {rmse:8.4f} | "
                f"SSIM: {ssim:.4f}"
            )

    # =================================================
    # OVERALL SUMMARY
    # =================================================

    summary = []

    for method in METHODS:

        rows = [
            row for row in details
            if row["method"] == method
        ]

        summary.append({
            "method": method,
            "images": len(rows),
            "mean_rmse": float(np.mean([
                row["rmse"] for row in rows
            ])),
            "mean_ssim": float(np.mean([
                row["ssim"] for row in rows
            ])),
            "mean_previous_processing_time":
                float(np.mean([
                    row["previous_processing_time"]
                    for row in rows
                ]))
        })

    # =================================================
    # SCARB PAIRED COMPARISON
    # =================================================

    lookup = {
        (row["filename"], row["method"]): row
        for row in details
    }

    comparisons = []

    scarb_summary = next(
        row for row in summary
        if row["method"] == "SCARB"
    )

    tolerance = 1e-6

    for baseline in METHODS:

        if baseline == "SCARB":
            continue

        baseline_summary = next(
            row for row in summary
            if row["method"] == baseline
        )

        rmse_gains = []
        ssim_gains = []

        for filename in filenames:

            scarb = lookup[(filename, "SCARB")]
            other = lookup[(filename, baseline)]

            rmse_gains.append(
                other["rmse"] - scarb["rmse"]
            )

            ssim_gains.append(
                scarb["ssim"] - other["ssim"]
            )

        rmse_gains = np.array(rmse_gains)
        ssim_gains = np.array(ssim_gains)

        baseline_rmse = baseline_summary["mean_rmse"]

        comparisons.append({
            "baseline": baseline,

            "rmse_improvement_percent":
                100 * (
                    baseline_rmse
                    - scarb_summary["mean_rmse"]
                ) / baseline_rmse
                if baseline_rmse != 0 else float("nan"),

            "mean_ssim_gain":
                scarb_summary["mean_ssim"]
                - baseline_summary["mean_ssim"],

            "rmse_improved": int(np.sum(
                rmse_gains > tolerance
            )),

            "rmse_unchanged": int(np.sum(
                np.abs(rmse_gains) <= tolerance
            )),

            "rmse_worse": int(np.sum(
                rmse_gains < -tolerance
            )),

            "ssim_improved": int(np.sum(
                ssim_gains > tolerance
            )),

            "ssim_unchanged": int(np.sum(
                np.abs(ssim_gains) <= tolerance
            )),

            "ssim_worse": int(np.sum(
                ssim_gains < -tolerance
            ))
        })

    # =================================================
    # SAVE RESULTS
    # =================================================

    save_csv(
        RESULT_DIR / "benchmark_details.csv",
        details
    )

    save_csv(
        RESULT_DIR / "benchmark_summary.csv",
        summary
    )

    save_csv(
        RESULT_DIR / "scarb_comparison.csv",
        comparisons
    )

    # =================================================
    # DISPLAY FINAL RESULTS
    # =================================================

    print("\n" + "=" * 70)
    print("STANDARDISED BENCHMARK RESULTS")
    print("=" * 70)

    print("Documents:", len(filenames))
    print("Methods:", len(METHODS))
    print("Total evaluations:", len(details))

    print(
        f"\n{'Method':<22}"
        f"{'RMSE':>10}"
        f"{'SSIM':>10}"
        f"{'Time (s)':>12}"
    )

    for row in summary:

        print(
            f"{row['method']:<22}"
            f"{row['mean_rmse']:>10.4f}"
            f"{row['mean_ssim']:>10.4f}"
            f"{row['mean_previous_processing_time']:>12.4f}"
        )

    print("\n" + "=" * 70)
    print("SCARB PAIRED COMPARISON")
    print("=" * 70)

    for row in comparisons:

        print("\nSCARB versus", row["baseline"])

        print(
            "RMSE improvement: "
            f"{row['rmse_improvement_percent']:.2f}%"
        )

        print(
            "Mean SSIM gain: "
            f"{row['mean_ssim_gain']:+.4f}"
        )

        print(
            "RMSE improved / unchanged / worse:",
            row["rmse_improved"],
            "/",
            row["rmse_unchanged"],
            "/",
            row["rmse_worse"]
        )

        print(
            "SSIM improved / unchanged / worse:",
            row["ssim_improved"],
            "/",
            row["ssim_unchanged"],
            "/",
            row["ssim_worse"]
        )

    print("\nResults saved to:")
    print(RESULT_DIR)

    print("\nEvaluation completed successfully.")

    print(
        "Note: Processing times are retained "
        "from previous experimental runs."
    )

    print("=" * 70)


if __name__ == "__main__":
    main()
