
import csv
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt


# ==========================================
# 1. Project settings
# ==========================================

project_folder = Path(__file__).resolve().parent

results_path = (
    project_folder
    / "shadow_stress_details.csv"
)

manifest_path = (
    project_folder
    / "data"
    / "shadow_stress"
    / "shadow_stress_manifest.csv"
)

output_folder = (
    project_folder
    / "shadow_stress_analysis"
)

output_folder.mkdir(exist_ok=True)


# ==========================================
# 2. Load evaluation results
# ==========================================

with results_path.open(
        "r", newline="", encoding="utf-8-sig"
) as file:

    rows = list(csv.DictReader(file))

if len(rows) != 30:
    raise ValueError(
        f"Expected 30 images. Found {len(rows)}."
    )


# ==========================================
# 3. Load shadow severity information
# ==========================================

with manifest_path.open(
        "r", newline="", encoding="utf-8-sig"
) as file:

    manifest = {
        row["filename"]: row
        for row in csv.DictReader(file)
    }

if (
    len(manifest) != 30
    or {row["filename"] for row in rows}
    != set(manifest)
):
    raise ValueError(
        "Evaluation results and manifest do not match."
    )


# ==========================================
# 4. Group images by shadow strength
# ==========================================

levels = [
    "mild",
    "moderate",
    "severe"
]

groups = {
    level: []
    for level in levels
}

for row in rows:

    information = manifest[row["filename"]]

    level = information["shadow_level"]

    row["shadow_level"] = level

    row["shadow_strength"] = (
        information["shadow_strength"]
    )

    row["source_document"] = (
        information["source_document"]
    )

    groups[level].append(row)

source_sets = []

for level in levels:

    if len(groups[level]) != 10:
        raise ValueError(
            f"Expected 10 images for {level}."
        )

    sources = {
        row["source_document"]
        for row in groups[level]
    }

    if len(sources) != 10:
        raise ValueError(
            f"Repeated source document in {level}."
        )

    source_sets.append(sources)

if not all(
    sources == source_sets[0]
    for sources in source_sets
):
    raise ValueError(
        "Different documents used across shadow levels."
    )


# ==========================================
# 5. Define methods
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
# 6. Calculate performance by shadow level
# ==========================================

for level in levels:

    group = groups[level]

    print(
        f"\n{level.upper()} SHADOW"
        f" — {len(group)} images"
    )

    print(
        f"{'Method':<27}"
        f"{'Mean RMSE':>12}"
        f"{'Mean SSIM':>12}"
    )

    for method, label in methods:

        mean_rmse = np.mean([
            float(row[f"{method}_rmse"])
            for row in group
        ])

        mean_ssim = np.mean([
            float(row[f"{method}_ssim"])
            for row in group
        ])

        summary.append({
            "shadow_level": level,
            "image_count": len(group),
            "method": label,
            "mean_rmse": mean_rmse,
            "mean_ssim": mean_ssim
        })

        print(
            f"{label:<27}"
            f"{mean_rmse:>12.2f}"
            f"{mean_ssim:>12.4f}"
        )


# ==========================================
# 7. Compare SCARB with baseline methods
# ==========================================

print("\nSCARB RMSE IMPROVEMENT")

for level in levels:

    group = groups[level]

    proposed_rmse = np.mean([
        float(row["selective_rmse"])
        for row in group
    ])

    print(f"\n{level.upper()} SHADOW")

    for baseline, label in [
        ("rolling", "Rolling-ball"),
        ("morphological", "Morphological")
    ]:

        baseline_rmse = np.mean([
            float(row[f"{baseline}_rmse"])
            for row in group
        ])

        improvement = (
            (baseline_rmse - proposed_rmse)
            / baseline_rmse
        ) * 100

        print(
            f"Compared with {label}: "
            f"{improvement:+.2f}%"
        )


# ==========================================
# 8. Generate performance graphs
# ==========================================

colors = [
    "#999999",
    "#E5A84B",
    "#5086C1",
    "#54A878",
    "#855AB5"
]

positions = np.arange(len(levels))

for metric in ["rmse", "ssim"]:

    fig, ax = plt.subplots(
        figsize=(10, 6)
    )

    for index, (method, label) in enumerate(methods):

        values = [
            np.mean([
                float(row[f"{method}_{metric}"])
                for row in groups[level]
            ])
            for level in levels
        ]

        ax.plot(
            positions,
            values,
            marker="o",
            linewidth=2,
            markersize=7,
            label=label,
            color=colors[index]
        )

    ax.set_xticks(positions)

    ax.set_xticklabels([
        "Mild (25%)",
        "Moderate (50%)",
        "Severe (75%)"
    ])

    ax.set_xlabel("Artificial shadow strength")

    ax.set_ylabel(
        f"Mean {metric.upper()}"
    )

    ax.set_title(
        f"Controlled Shadow Stress Test: "
        f"{metric.upper()}"
    )

    ax.grid(alpha=0.25)

    if metric == "rmse":
        ax.set_ylim(bottom=0)

    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.15),
        ncol=3
    )

    plt.tight_layout()

    figure_path = (
        output_folder
        / f"stress_{metric}_comparison.png"
    )

    plt.savefig(
        figure_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(f"\nFigure saved: {figure_path}")


# ==========================================
# 9. Save detailed results
# ==========================================

details_path = (
    output_folder
    / "stress_details.csv"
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
# 10. Save summary results
# ==========================================

summary_path = (
    output_folder
    / "stress_summary.csv"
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


print(f"\nDetails saved: {details_path}")
print(f"Summary saved: {summary_path}")

print("\nControlled stress analysis completed successfully.")
