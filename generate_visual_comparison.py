import csv
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from PIL import Image


METHODS = [
    ("original", "Original"),
    ("uniform", "Uniform Brightening"),
    ("rolling", "Rolling-ball R10"),
    ("morphological", "Morphological K11"),
    ("selective", "Proposed SCARB"),
    ("ground_truth", "Ground Truth")
]


def find_image(project, filename, method):

    excluded_folders = {
        ".venv",
        "ocr_evaluation",
        "shadow_stress",
        "shadow_stress_corrected_images",
        "visual_comparison"
    }

    candidates = []

    for path in project.rglob(filename):

        parts = path.relative_to(project).parts
        folders = [part.lower() for part in parts[:-1]]

        if excluded_folders.intersection(folders):
            continue

        if method == "ground_truth":

            if "gt" in folders and "final_test" in folders:
                candidates.append(path)

        elif method == "original":

            if (
                "img" in folders
                and "final_test" in folders
            ):
                candidates.append(path)

        elif method in folders:

            candidates.append(path)

    if not candidates:

        raise FileNotFoundError(
            f"Cannot locate {method}/{filename}"
        )

    # Prefer final-test outputs if multiple copies exist
    candidates.sort(
        key=lambda path: (
            "final_test" not in str(path).lower(),
            "clean_dataset" not in str(path).lower(),
            len(str(path))
        )
    )

    return candidates[0]


def load_image(path):

    with Image.open(path) as image:

        return np.asarray(image.convert("RGB"))


def rmse_gain(row):

    return (
        float(row["rolling_rmse"])
        - float(row["selective_rmse"])
    )


def main():

    project = Path(__file__).resolve().parent

    details_path = (
        project / "clean_final_test_details.csv"
    )

    output_folder = project / "visual_comparison"
    output_folder.mkdir(exist_ok=True)

    with details_path.open(
            encoding="utf-8-sig"
    ) as file:

        rows = list(csv.DictReader(file))

    if len(rows) != 37:

        raise ValueError(
            f"Expected 37 clean final test images, "
            f"found {len(rows)}."
        )

    # Select representative documents

    best_case = max(rows, key=rmse_gain)

    worst_case = min(rows, key=rmse_gain)

    median_rmse = np.median([
        float(row["selective_rmse"])
        for row in rows
    ])

    excluded_filenames = {
        best_case["filename"],
        worst_case["filename"]
    }

    if "graphics_coverage" in rows[0]:
        graphics_case = max(
            rows,
            key=lambda row: float(
                row["graphics_coverage"]
            )
        )

        excluded_filenames.add(
            graphics_case["filename"]
        )

    typical_case = min(
        [
            row for row in rows
            if row["filename"] not in excluded_filenames
        ],
        key=lambda row: abs(
            float(row["selective_rmse"])
            - median_rmse
        )
    )

    cases = [
        ("best_case", "Best SCARB Improvement", best_case),
        ("worst_case", "Worst SCARB Improvement", worst_case),
        ("typical_case", "Typical SCARB Performance", typical_case)
    ]

    if "graphics_coverage" in rows[0]:

        graphics_case = max(
            rows,
            key=lambda row: float(
                row["graphics_coverage"]
            )
        )

        cases.append((
            "graphics_case",
            "Highest Graphics Coverage",
            graphics_case
        ))

    print("QUALITATIVE VISUAL EVALUATION")

    selection_rows = []

    for case_name, case_title, row in cases:

        filename = row["filename"]

        print(f"\nCase: {case_title}")
        print(f"Document: {filename}")
        print(f"SCARB RMSE gain: {rmse_gain(row):.4f}")

        fig, axes = plt.subplots(
            1, 6,
            figsize=(21, 6)
        )

        for ax, (method, label) in zip(
                axes, METHODS
        ):

            path = find_image(
                project,
                filename,
                method
            )

            print(f"{label}: {path}")

            image = load_image(path)

            ax.imshow(image)
            ax.axis("off")

            if method == "ground_truth":

                title = label

            else:

                rmse = float(
                    row[f"{method}_rmse"]
                )

                ssim = float(
                    row[f"{method}_ssim"]
                )

                title = (
                    f"{label}\n"
                    f"RMSE: {rmse:.2f}\n"
                    f"SSIM: {ssim:.4f}"
                )

            ax.set_title(
                title,
                fontsize=11
            )

        fig.suptitle(
            f"{case_title} — {filename}",
            fontsize=16
        )

        plt.tight_layout(
            rect=[0, 0, 1, 0.92]
        )

        save_path = (
            output_folder
            / f"{case_name}.png"
        )

        plt.savefig(
            save_path,
            dpi=300,
            bbox_inches="tight"
        )

        plt.close()

        selection_rows.append({
            "case": case_name,
            "filename": filename,
            "rolling_rmse": row["rolling_rmse"],
            "selective_rmse": row["selective_rmse"],
            "scarb_rmse_gain": rmse_gain(row)
        })

        print(f"Figure saved: {save_path}")

    manifest_path = (
        output_folder / "selected_cases.csv"
    )

    with manifest_path.open(
            "w",
            newline="",
            encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(selection_rows[0])
        )

        writer.writeheader()
        writer.writerows(selection_rows)

    print(f"\nManifest saved: {manifest_path}")

    print(
        "\nQualitative visual comparison "
        "completed successfully."
    )


if __name__ == "__main__":
    main()