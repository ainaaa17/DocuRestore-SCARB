
import csv
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt


# ==========================================
# 1. Project paths
# ==========================================

project_folder = Path(__file__).resolve().parent

input_path = (
    project_folder
    / "clean_final_test_details.csv"
)

output_folder = (
    project_folder
    / "severity_analysis"
)

output_folder.mkdir(exist_ok=True)


# ==========================================
# 2. Load cleaned evaluation results
# ==========================================

with input_path.open(
        "r", newline="", encoding="utf-8-sig"
) as file:

    reader = csv.DictReader(file)
    rows = list(reader)

if len(rows) != 37:
    raise ValueError(
        f"Expected 37 images, found {len(rows)}."
    )

print(f"Total images: {len(rows)}")


# ==========================================
# 3. Divide images into severity groups
# ==========================================

rows.sort(
    key=lambda row: (
        float(row["original_rmse"]),
        row["filename"]
    )
)

indices = np.array_split(
    np.arange(len(rows)), 3
)

categories = [
    "Low",
    "Medium",
    "High"
]

groups = {}

for category, group_indices in zip(
        categories, indices
):

    groups[category] = [
        rows[index]
        for index in group_indices
    ]

    for index in group_indices:
        rows[index]["severity"] = category


# ==========================================
# 4. Display group information
# ==========================================

print("\nSHADOW DEGRADATION GROUPS")

for category, group in groups.items():

    original_rmse = [
        float(row["original_rmse"])
        for row in group
    ]

    print(
        f"{category}: {len(group)} images"
    )

    print(
        f"Original RMSE range: "
        f"{min(original_rmse):.2f} - "
        f"{max(original_rmse):.2f}"
    )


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
# 6. Evaluate each severity group
# ==========================================

for category, group in groups.items():

    print(f"\n{category.upper()} DEGRADATION")

    print(
        f"{'Method':<25}"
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
            "severity": category,
            "image_count": len(group),
            "method": label,
            "mean_rmse": mean_rmse,
            "mean_ssim": mean_ssim
        })

        print(
            f"{label:<25}"
            f"{mean_rmse:>12.2f}"
            f"{mean_ssim:>12.4f}"
        )


# ==========================================
# 7. Compare SCARB with rolling-ball
# ==========================================

print("\nSCARB IMPROVEMENT BY SEVERITY")

for category, group in groups.items():

    rolling_rmse = np.mean([
        float(row["rolling_rmse"])
        for row in group
    ])

    selective_rmse = np.mean([
        float(row["selective_rmse"])
        for row in group
    ])

    improvement = (
        (rolling_rmse - selective_rmse)
        / rolling_rmse
    ) * 100

    print(
        f"{category}: "
        f"{improvement:+.2f}%"
    )


# ==========================================
# 8. Generate RMSE and SSIM charts
# ==========================================

positions = np.arange(len(categories))

bar_width = 0.15

colors = [
    "#999999",
    "#E5A84B",
    "#5086C1",
    "#54A878",
    "#855AB5"
]

for metric in ["rmse", "ssim"]:

    fig, ax = plt.subplots(
        figsize=(12, 6)
    )

    for index, (method, label) in enumerate(methods):

        values = [
            np.mean([
                float(row[f"{method}_{metric}"])
                for row in groups[category]
            ])
            for category in categories
        ]

        bars = ax.bar(
            positions + (index - 2) * bar_width,
            values,
            width=bar_width,
            label=label,
            color=colors[index]
        )

        ax.bar_label(
            bars,
            fmt="%.2f" if metric == "rmse"
            else "%.4f",
            fontsize=8,
            padding=3
        )

    ax.set_xticks(positions)
    ax.set_xticklabels(categories)

    ax.set_xlabel("Initial degradation group")

    ax.set_ylabel(
        f"Mean {metric.upper()}"
    )

    ax.set_title(
        f"{metric.upper()} Performance "
        f"Across Shadow Degradation Groups"
    )

    if metric == "ssim":
        ax.set_ylim(0, 1.15)
    else:
        ax.set_ylim(bottom=0)
        ax.margins(y=0.15)

    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.15),
        ncol=3
    )

    ax.grid(
        axis="y",
        alpha=0.2
    )

    plt.tight_layout()

    figure_path = (
        output_folder
        / f"severity_{metric}_comparison.png"
    )

    plt.savefig(
        figure_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(f"Figure saved: {figure_path}")


# ==========================================
# 9. Save detailed results
# ==========================================

details_path = (
    output_folder
    / "severity_details.csv"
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
    / "severity_summary.csv"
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

print("\nSeverity analysis completed successfully.")
