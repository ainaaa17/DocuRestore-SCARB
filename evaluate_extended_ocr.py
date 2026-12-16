
import csv
from pathlib import Path

import pytesseract
from PIL import Image

from evaluate_ocr import normalize_text, edit_distance


PROJECT = Path(__file__).resolve().parent

OCR_FOLDER = PROJECT / "ocr_evaluation"

REFERENCE_FOLDER = OCR_FOLDER / "reference_text"

METHOD_IMAGE_FOLDER = OCR_FOLDER / "method_images"

FSENET_FOLDER = (
    PROJECT / "fsenet_results" / "corrected_images"
)

OUTPUT_FOLDER = PROJECT / "extended_ocr_results"


METHODS = [
    ("original", "Original"),
    ("uniform", "Uniform brightening"),
    ("rolling", "Rolling-ball R10"),
    ("morphological", "Morphological K11"),
    ("fsenet", "FSENet"),
    ("selective", "Proposed SCARB")
]


DOCUMENT_IDS = [
    "13492",
    "13742",
    "13759",
    "13848",
    "13932",
    "13959",
    "14105",
    "14193"
]


def get_image_path(method, filename):

    if method == "fsenet":
        return FSENET_FOLDER / filename

    return METHOD_IMAGE_FOLDER / method / filename


def save_csv(path, rows):

    with path.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0])
        )

        writer.writeheader()
        writer.writerows(rows)


def verify_files():

    print("Checking required files...")

    missing = []

    for document_id in DOCUMENT_IDS:

        reference_path = (
            REFERENCE_FOLDER / f"{document_id}.txt"
        )

        if not reference_path.is_file():
            missing.append(str(reference_path))

        filename = f"{document_id}.png"

        for method, label in METHODS:

            image_path = get_image_path(
                method,
                filename
            )

            if not image_path.is_file():
                missing.append(str(image_path))

    if missing:

        print("\nMissing files:")

        for path in missing:
            print(path)

        raise FileNotFoundError(
            "Required OCR files are missing."
        )

    print("All required files found.")

    # Verify consistent image dimensions
    for document_id in DOCUMENT_IDS:

        filename = f"{document_id}.png"

        original_path = get_image_path(
            "original",
            filename
        )

        with Image.open(original_path) as image:
            expected_size = image.size

        for method, label in METHODS:

            image_path = get_image_path(
                method,
                filename
            )

            with Image.open(image_path) as image:

                if image.size != expected_size:

                    raise ValueError(
                        f"Dimension mismatch: "
                        f"{method}/{filename}. "
                        f"Expected {expected_size}, "
                        f"found {image.size}"
                    )

    print("All image dimensions verified.")


def main():

    print("=" * 65)
    print("EXTENDED OCR EVALUATION")
    print("=" * 65)

    print(
        "Tesseract version:",
        pytesseract.get_tesseract_version()
    )

    print(f"Documents: {len(DOCUMENT_IDS)}")
    print(f"Methods: {len(METHODS)}")

    print(
        f"Total evaluations: "
        f"{len(DOCUMENT_IDS) * len(METHODS)}"
    )

    print("Language: English")
    print("OCR configuration: --oem 3 --psm 3")
    print("Image mode: Grayscale")
    print("Metric: Character Error Rate (CER)")
    print("Excluded documents: 13502, 13650")

    print("-" * 65)

    verify_files()

    OUTPUT_FOLDER.mkdir(exist_ok=True)

    rows = []

    for index, document_id in enumerate(
        DOCUMENT_IDS,
        start=1
    ):

        filename = f"{document_id}.png"

        reference_path = (
            REFERENCE_FOLDER / f"{document_id}.txt"
        )

        reference = normalize_text(
            reference_path.read_text(
                encoding="utf-8-sig"
            )
        )

        if not reference:

            raise ValueError(
                f"Empty reference: {document_id}"
            )

        print("\n" + "-" * 65)

        print(
            f"Document {index}/{len(DOCUMENT_IDS)}: "
            f"{filename}"
        )

        print(
            f"Reference characters: {len(reference)}"
        )

        for method, label in METHODS:

            image_path = get_image_path(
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

            method_folder = (
                OUTPUT_FOLDER / method
            )

            method_folder.mkdir(exist_ok=True)

            text_path = (
                method_folder / f"{document_id}.txt"
            )

            text_path.write_text(
                prediction_raw,
                encoding="utf-8"
            )

            print(
                f"{label:<25}"
                f"CER = {cer:>8.2f}%",
                flush=True
            )

    summary = []

    print("\n" + "=" * 65)
    print("FINAL EXTENDED OCR RESULTS")
    print("=" * 65)

    print(
        f"{'Method':<25}"
        f"{'Mean CER':>15}"
        f"{'Weighted CER':>20}"
    )

    print("-" * 65)

    for method, label in METHODS:

        method_rows = [
            row for row in rows
            if row["method"] == method
        ]

        mean_cer = (
            sum(
                row["cer_percent"]
                for row in method_rows
            )
            / len(method_rows)
        )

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
            f"{label:<25}"
            f"{mean_cer:>14.2f}%"
            f"{weighted_cer:>19.2f}%"
        )

    details_path = (
        OUTPUT_FOLDER / "extended_ocr_details.csv"
    )

    summary_path = (
        OUTPUT_FOLDER / "extended_ocr_summary.csv"
    )

    save_csv(details_path, rows)
    save_csv(summary_path, summary)

    scarb_mean = next(
        row["mean_cer_percent"]
        for row in summary
        if row["method"] == "Proposed SCARB"
    )

    print("\n" + "=" * 65)
    print("SCARB RELATIVE CER IMPROVEMENT")
    print("=" * 65)

    for row in summary:

        if row["method"] == "Proposed SCARB":
            continue

        baseline = row["mean_cer_percent"]

        if baseline == 0:

            print(
                f"{row['method']:<25}"
                "Undefined (zero baseline CER)"
            )

            continue

        improvement = (
            (baseline - scarb_mean)
            / baseline
        ) * 100

        print(
            f"{row['method']:<25}"
            f"{improvement:>+10.2f}%"
        )

    print("\n" + "=" * 65)
    print("EXTENDED OCR EVALUATION COMPLETED")
    print("=" * 65)

    print(f"Documents: {len(DOCUMENT_IDS)}")
    print(f"Methods: {len(METHODS)}")
    print(f"Total evaluations: {len(rows)}")

    print("\nDetails saved to:")
    print(details_path)

    print("\nSummary saved to:")
    print(summary_path)

    print("\nOutput folder:")
    print(OUTPUT_FOLDER)

    print("=" * 65)


if __name__ == "__main__":
    main()
