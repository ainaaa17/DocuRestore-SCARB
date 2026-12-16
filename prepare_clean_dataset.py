import csv
import shutil
from pathlib import Path


def main():

    project_folder = Path(__file__).resolve().parent

    data_folder = project_folder / "data"

    # Exclude confirmed repeated pages.
    # Keep the lowest filename within each retained group.

    exclusions = {
        "val": set(),

        "test": {
            "13517.png",
            "13879.png",
            "13579.png",
            "13713.png",
            "13715.png",
            "13718.png",
            "13838.png",
            "13522.png"
        },

        "final_test": {
            "13518.png",
            "14031.png",
            "13870.png",
            "13575.png",
            "13593.png",
            "13616.png",
            "13727.png",
            "13841.png",
            "13817.png",
            "13934.png",
            "13608.png",
            "13889.png",
            "14057.png"
        }
    }

    # New folder; original dataset remains unchanged.

    clean_folder = data_folder / "clean_dataset"

    if clean_folder.exists():
        raise FileExistsError(
            "clean_dataset already exists. "
            "Use a new folder name before running again."
        )

    records = []

    for subset, excluded_names in exclusions.items():

        source_folder = data_folder / subset

        destination_folder = (
            clean_folder / subset
        )

        for folder in ["img", "gt"]:

            (destination_folder / folder).mkdir(
                parents=True,
                exist_ok=True
            )

        image_paths = sorted(
            (source_folder / "img").glob("*.png")
        )

        kept = 0
        excluded = 0

        for path in image_paths:

            reference = (
                source_folder / "gt" / path.name
            )

            if not reference.exists():
                raise FileNotFoundError(reference)

            if path.name in excluded_names:

                decision = "excluded"
                excluded += 1

                print(
                    f"Excluded {subset}/{path.name}"
                )

            else:

                decision = "retained"

                shutil.copy2(
                    path,
                    destination_folder
                    / "img"
                    / path.name
                )

                shutil.copy2(
                    reference,
                    destination_folder
                    / "gt"
                    / path.name
                )

                kept += 1

            records.append({
                "subset": subset,
                "filename": path.name,
                "decision": decision
            })

        print(f"\n{subset} SUMMARY")
        print(f"Original: {len(image_paths)}")
        print(f"Retained: {kept}")
        print(f"Excluded: {excluded}")
        print()

    # Save dataset preparation record

    output_path = (
        project_folder / "clean_dataset_manifest.csv"
    )

    with output_path.open(
        "w", newline="", encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=[
                "subset",
                "filename",
                "decision"
            ]
        )

        writer.writeheader()
        writer.writerows(records)

    print("Dataset preparation completed.")
    print(f"Clean dataset: {clean_folder}")
    print(f"Manifest: {output_path}")
    print("Original dataset was not modified.")


if __name__ == "__main__":
    main()