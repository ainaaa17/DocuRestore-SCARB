import csv
from itertools import combinations
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.fft import dctn


# 1. Generate a perceptual hash

def perceptual_hash(image_path):

    with Image.open(image_path) as source:

        image = source.convert("L")

        image = image.resize(
            (32, 32),
            Image.Resampling.LANCZOS
        )

    pixels = np.asarray(
        image,
        dtype=np.float64
    )

    # Discrete Cosine Transform
    frequencies = dctn(
        pixels,
        norm="ortho"
    )

    # Keep low-frequency information
    low_frequency = frequencies[:8, :8]

    values = low_frequency.flatten()[1:]

    median = np.median(values)

    return values > median


# 2. Calculate the difference between hashes

def hamming_distance(hash1, hash2):

    return int(
        np.count_nonzero(hash1 != hash2)
    )


# 3. Main verification

def main():

    project_folder = Path(__file__).resolve().parent

    data_folder = project_folder / "data"

    subsets = [
        "val",
        "test",
        "final_test"
    ]

    expected_counts = {
        "val": 10,
        "test": 50,
        "final_test": 50
    }

    # Similarity threshold
    threshold = 8

    records = []

    # 4. Load reference images

    for subset in subsets:

        reference_folder = (
            data_folder / subset / "gt"
        )

        image_paths = sorted(
            reference_folder.glob("*.png")
        )

        print(
            f"{subset}: "
            f"{len(image_paths)} reference images"
        )

        if len(image_paths) != expected_counts[subset]:

            raise ValueError(
                f"Unexpected image count in {subset}"
            )

        for path in image_paths:

            records.append({
                "subset": subset,
                "filename": path.name,
                "hash": perceptual_hash(path)
            })

    # 5. Compare reference images

    print("\nChecking document similarities...")

    candidates = []

    for first, second in combinations(records, 2):

        distance = hamming_distance(
            first["hash"],
            second["hash"]
        )

        if distance <= threshold:

            cross_subset = (
                first["subset"] != second["subset"]
            )

            candidates.append({
                "subset_1": first["subset"],
                "filename_1": first["filename"],
                "subset_2": second["subset"],
                "filename_2": second["filename"],
                "hash_distance": distance,
                "cross_subset": cross_subset
            })

    # 6. Sort suspected document variants

    candidates.sort(
        key=lambda row: row["hash_distance"]
    )

    print("\nPOTENTIALLY SIMILAR DOCUMENTS")

    for row in candidates:

        print(
            f'{row["subset_1"]}/'
            f'{row["filename_1"]}  <-->  '
            f'{row["subset_2"]}/'
            f'{row["filename_2"]}  |  '
            f'Distance: {row["hash_distance"]}'
        )

    # 7. Count cross-subset candidates

    cross_subset_candidates = [
        row for row in candidates
        if row["cross_subset"]
    ]

    print("\nVERIFICATION SUMMARY")

    print(
        f"Total reference images: "
        f"{len(records)}"
    )

    print(
        f"Total image comparisons: "
        f"{len(records) * (len(records) - 1) // 2}"
    )

    print(
        f"Similarity threshold: {threshold}"
    )

    print(
        f"Potentially similar pairs: "
        f"{len(candidates)}"
    )

    print(
        f"Cross-subset similar pairs: "
        f"{len(cross_subset_candidates)}"
    )

    # 8. Save the results

    output_path = (
        project_folder
        / "document_variant_candidates.csv"
    )

    fieldnames = [
        "subset_1",
        "filename_1",
        "subset_2",
        "filename_2",
        "hash_distance",
        "cross_subset"
    ]

    with output_path.open(
            "w",
            newline="",
            encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(candidates)

    print(f"\nResults saved to: {output_path}")

    print(
        "Manual verification is required "
        "for suspected document variants."
    )

    print("\nVerification completed successfully.")


if __name__ == "__main__":
    main()