import csv
from pathlib import Path

import matplotlib.pyplot as plt
from PIL import Image


def main():

    project_folder = Path(__file__).resolve().parent

    data_folder = project_folder / "data"

    csv_path = (
        project_folder
        / "document_variant_candidates.csv"
    )

    output_folder = (
        project_folder
        / "within_subset_figures"
    )

    output_folder.mkdir(exist_ok=True)

    # Read suspected document variants

    with csv_path.open(
            "r", encoding="utf-8"
    ) as file:

        candidates = list(
            csv.DictReader(file)
        )

    # Keep only cross-subset pairs

    candidates = [
        row for row in candidates
        if row["cross_subset"].lower() == "false"
    ]

    print(
        f"Within-subset candidates: "
        f"{len(candidates)}"
    )

    # Generate comparison figures

    for index, row in enumerate(
            candidates, start=1
    ):

        first_path = (
            data_folder
            / row["subset_1"]
            / "gt"
            / row["filename_1"]
        )

        second_path = (
            data_folder
            / row["subset_2"]
            / "gt"
            / row["filename_2"]
        )

        with Image.open(first_path) as source:
            first = source.convert("RGB")

        with Image.open(second_path) as source:
            second = source.convert("RGB")

        fig, axes = plt.subplots(
            1, 2, figsize=(12, 9)
        )

        axes[0].imshow(first)

        axes[0].set_title(
            f'{row["subset_1"]}/'
            f'{row["filename_1"]}'
        )

        axes[0].axis("off")

        axes[1].imshow(second)

        axes[1].set_title(
            f'{row["subset_2"]}/'
            f'{row["filename_2"]}'
        )

        axes[1].axis("off")

        fig.suptitle(
            f'Pair {index}: '
            f'Hamming distance = '
            f'{row["hash_distance"]}',
            fontsize=16
        )

        plt.tight_layout(
            rect=[0, 0, 1, 0.95]
        )

        output_path = (
            output_folder
            / f"pair_{index:02d}.png"
        )

        plt.savefig(
            output_path,
            dpi=150,
            bbox_inches="tight"
        )

        plt.close(fig)

        print(
            f"Saved pair {index}/"
            f"{len(candidates)}: "
            f"{output_path.name}"
        )

    print("\nAll comparison figures generated.")

    print(
        f"Output folder: {output_folder}"
    )


if __name__ == "__main__":
    main()