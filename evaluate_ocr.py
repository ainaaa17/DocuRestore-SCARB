import csv
import re
import shutil
import unicodedata
from pathlib import Path

import pytesseract
from PIL import Image


PROJECT = Path(__file__).resolve().parent
OCR_FOLDER = PROJECT / "ocr_evaluation"
REFERENCE_FOLDER = OCR_FOLDER / "reference_text"

# Tesseract installation
if not shutil.which("tesseract"):
    pytesseract.pytesseract.tesseract_cmd = (
        r"C:\Program Files\Tesseract-OCR\tesseract.exe"
    )

METHODS = [
    ("original", "Original"),
    ("uniform", "Uniform brightening"),
    ("rolling", "Rolling-ball R10"),
    ("morphological", "Morphological K11"),
    ("selective", "Proposed SCARB")
]

EXCLUDED_IMAGES = {
    "13502",
    "13650"
}


# Normalize text consistently
def normalize_text(text):

    text = unicodedata.normalize("NFKC", text)

    text = text.replace("’", "'")
    text = text.replace("‘", "'")
    text = text.replace("“", '"')
    text = text.replace("”", '"')

    text = re.sub(r"\s+", " ", text)

    return text.strip()


# Calculate Levenshtein edit distance
def edit_distance(reference, prediction):

    previous = list(range(len(prediction) + 1))

    for i, ref_char in enumerate(reference, start=1):

        current = [i]

        for j, pred_char in enumerate(
                prediction, start=1
        ):

            cost = int(ref_char != pred_char)

            current.append(min(
                current[j - 1] + 1,
                previous[j] + 1,
                previous[j - 1] + cost
            ))

        previous = current

    return previous[-1]


# Locate method image
def find_method_image(method, filename):

    candidates = [
        path
        for path in OCR_FOLDER.rglob(filename)
        if method in path.relative_to(
            OCR_FOLDER
        ).parts[:-1]
    ]

    if len(candidates) != 1:

        raise ValueError(
            f"Expected one image for "
            f"{method}/{filename}, "
            f"found {len(candidates)}"
        )

    return candidates[0]


def main():

    reference_files = sorted([
        path
        for path in REFERENCE_FOLDER.glob("*.txt")
        if path.stem not in EXCLUDED_IMAGES
    ])

    if len(reference_files) != 8:

        raise ValueError(
            f"Expected 8 reference documents, "
            f"found {len(reference_files)}."
        )

    output_folder = PROJECT / "ocr_results"
    output_folder.mkdir(exist_ok=True)

    rows = []

    print("OCR EVALUATION")
    print(f"Documents: {len(reference_files)}")
    print("Methods: 5")
    print("Total evaluations: 40")

    for index, ref_path in enumerate(
            reference_files, start=1
    ):

        filename = ref_path.stem + ".png"

        print(
            f"\nDocument {index}/8: {filename}",
            flush=True
        )

        reference = normalize_text(
            ref_path.read_text(encoding="utf-8-sig")
        )

        if not reference:
            raise ValueError(
                f"Empty reference: {ref_path.name}"
            )

        for method, label in METHODS:

            image_path = find_method_image(
                method,
                filename
            )

            with Image.open(image_path) as image:

                prediction_raw = (
                    pytesseract.image_to_string(
                        image.convert("L"),
                        lang="eng",
                        config="--oem 3 --psm 3"
                    )
                )

            prediction = normalize_text(
                prediction_raw
            )

            errors = edit_distance(
                reference,
                prediction
            )

            cer = (
                errors / len(reference)
            ) * 100

            rows.append({
                "filename": filename,
                "method": method,
                "reference_characters": len(reference),
                "recognized_characters": len(prediction),
                "character_errors": errors,
                "cer_percent": cer
            })

            # Save recognized text
            method_folder = (
                output_folder / method
            )

            method_folder.mkdir(exist_ok=True)

            (
                method_folder /
                f"{ref_path.stem}.txt"
            ).write_text(
                prediction_raw,
                encoding="utf-8"
            )

            print(
                f"{label:<25}"
                f"CER = {cer:>8.2f}%",
                flush=True
            )

    # Calculate mean CER
    summary = []

    print("\nFINAL OCR RESULTS")
    print("-" * 50)

    print(
        f"{'Method':<28}"
        f"{'Mean CER (%)':>15}"
    )

    for method, label in METHODS:

        method_rows = [
            row for row in rows
            if row["method"] == method
        ]

        mean_cer = sum(
            row["cer_percent"]
            for row in method_rows
        ) / len(method_rows)

        weighted_cer = (
            sum(
                row["character_errors"]
                for row in method_rows
            )
            /
            sum(
                row["reference_characters"]
                for row in method_rows
            )
        ) * 100

        summary.append({
            "method": label,
            "documents": len(method_rows),
            "mean_cer_percent": mean_cer,
            "weighted_cer_percent": weighted_cer
        })

        print(
            f"{label:<28}"
            f"{mean_cer:>14.2f}%"
        )

    # Save detailed results
    details_path = (
        output_folder / "ocr_details.csv"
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

    # Save summary
    summary_path = (
        output_folder / "ocr_summary.csv"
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

    print("\nDetails saved to:", details_path)
    print("Summary saved to:", summary_path)

    print("\nOCR evaluation completed successfully.")


if __name__ == "__main__":
    main()