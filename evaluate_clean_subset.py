
import csv
from pathlib import Path
import numpy as np


# ==========================================
# 1. Project paths
# ==========================================

project_folder = Path(__file__).resolve().parent

clean_folder = (
    project_folder
    / "data"
    / "clean_dataset"
    / "final_test"
)

results_path = (
    project_folder
    / "expanded_test_details.csv"
)


# ==========================================
# 2. Identify retained images
# ==========================================

retained_images = {
    path.name
    for path in (clean_folder / "img").glob("*.png")
}

reference_images = {
    path.name
    for path in (clean_folder / "gt").glob("*.png")
}

if retained_images != reference_images:
    raise ValueError(
        "Shadow and reference images do not match."
    )

if len(retained_images) != 37:
    raise ValueError(
        f"Expected 37 images, found "
        f"{len(retained_images)}."
    )

print(
    f"Clean final test images: "
    f"{len(retained_images)}"
)


# ==========================================
# 3. Load previous evaluation results
# ==========================================

with results_path.open(
        "r", newline="", encoding="utf-8-sig"
) as file:

    reader = csv.DictReader(file)
    all_rows = list(reader)


# ==========================================
# 4. Keep only the cleaned dataset results
# ==========================================

clean_rows = [
    row for row in all_rows
    if row["filename"] in retained_images
]

if (
    len(clean_rows) != 37
    or {row["filename"] for row in clean_rows}
    != retained_images
):
    raise ValueError(
        "Previous results do not match "
        "the cleaned dataset."
    )

print(f"Previous evaluation rows: {len(all_rows)}")
print(f"Retained evaluation rows: {len(clean_rows)}")
print(f"Excluded evaluation rows: "
      f"{len(all_rows) - len(clean_rows)}")


# ==========================================
# 5. Define comparison methods
# ==========================================

methods = [
    ("original", "Original"),
    ("uniform", "Uniform brightening"),
    ("rolling", "Rolling-ball R10"),
    ("morphological", "Morphological K11"),
    ("selective", "Proposed SCARB")
]

summary = []


# ==========================================
# 6. Calculate mean performance
# ==========================================

print("\nCLEAN FINAL TEST RESULTS — 37 IMAGES")

print(
    f"{'Method':<27}"
    f"{'Mean RMSE':>12}"
    f"{'Mean SSIM':>12}"
    f"{'Time (s)':>12}"
)

for method, label in methods:

    mean_rmse = np.mean([
        float(row[f"{method}_rmse"])
        for row in clean_rows
    ])

    mean_ssim = np.mean([
        float(row[f"{method}_ssim"])
        for row in clean_rows
    ])

    mean_time = np.mean([
        float(row[f"{method}_time"])
        for row in clean_rows
    ])

    summary.append({
        "method": label,
        "mean_rmse": mean_rmse,
        "mean_ssim": mean_ssim,
        "mean_time": mean_time
    })

    print(
        f"{label:<27}"
        f"{mean_rmse:>12.2f}"
        f"{mean_ssim:>12.4f}"
        f"{mean_time:>12.4f}"
    )


# ==========================================
# 7. Compare SCARB with other methods
# ==========================================

def compare_methods(baseline, metric):

    improved = 0
    unchanged = 0
    worse = 0

    for row in clean_rows:

        baseline_value = float(
            row[f"{baseline}_{metric}"]
        )

        proposed_value = float(
            row[f"selective_{metric}"]
        )

        if np.isclose(
                baseline_value,
                proposed_value,
                atol=1e-6,
                rtol=0
        ):
            unchanged += 1

        elif (
            metric == "rmse"
            and proposed_value < baseline_value
        ) or (
            metric == "ssim"
            and proposed_value > baseline_value
        ):
            improved += 1

        else:
            worse += 1

    return improved, unchanged, worse


# ==========================================
# 8. Print paired comparison results
# ==========================================

for baseline, label in [
    ("rolling", "Rolling-ball"),
    ("morphological", "Morphological")
]:

    print(f"\nSCARB VS {label.upper()}")

    baseline_rmse = np.mean([
        float(row[f"{baseline}_rmse"])
        for row in clean_rows
    ])

    proposed_rmse = np.mean([
        float(row["selective_rmse"])
        for row in clean_rows
    ])

    improvement = (
        (baseline_rmse - proposed_rmse)
        / baseline_rmse
    ) * 100

    baseline_ssim = np.mean([
        float(row[f"{baseline}_ssim"])
        for row in clean_rows
    ])

    proposed_ssim = np.mean([
        float(row["selective_ssim"])
        for row in clean_rows
    ])

    print(
        f"RMSE improvement: {improvement:+.2f}%"
    )

    print(
        f"SSIM difference: "
        f"{proposed_ssim - baseline_ssim:+.4f}"
    )

    for metric in ["rmse", "ssim"]:

        improved, unchanged, worse = (
            compare_methods(baseline, metric)
        )

        print(f"\n{metric.upper()} comparison:")

        print(f"Improved: {improved}/37")
        print(f"Unchanged: {unchanged}/37")
        print(f"Worse: {worse}/37")


# ==========================================
# 9. Save cleaned detailed results
# ==========================================

details_path = (
    project_folder
    / "clean_final_test_details.csv"
)

with details_path.open(
        "w", newline="", encoding="utf-8"
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=list(clean_rows[0])
    )

    writer.writeheader()
    writer.writerows(clean_rows)


# ==========================================
# 10. Save cleaned summary results
# ==========================================

summary_path = (
    project_folder
    / "clean_final_test_summary.csv"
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

print("\nClean dataset evaluation completed successfully.")
