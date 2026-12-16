
import csv
import shutil
from pathlib import Path

import numpy as np
import pytesseract
from PIL import Image


# ==========================================
# 1. Configure Tesseract OCR
# ==========================================

pytesseract.pytesseract.tesseract_cmd = (
    r"C:\Program Files\Tesseract-OCR\tesseract.exe"
)

OCR_CONFIG = "--oem 3 --psm 3"


# ==========================================
# 2. Project paths
# ==========================================

project_folder = Path(__file__).resolve().parent

reference_folder = (
    project_folder
    / "data"
    / "clean_dataset"
    / "final_test"
    / "gt"
)

corrected_folder = (
    project_folder
    / "expanded_corrected_images"
)

output_folder = (
    project_folder
    / "ocr_evaluation"
)

reference_images_folder = (
    output_folder / "reference_images"
)

reference_text_folder = (
    output_folder / "reference_text"
)

method_images_folder = (
    output_folder / "method_images"
)

for folder in [
    reference_images_folder,
    reference_text_folder,
    method_images_folder
]:

    folder.mkdir(
        parents=True,
        exist_ok=True
    )


# ==========================================
# 3. Define comparison methods
# ==========================================

methods = [
    "original",
    "uniform",
    "rolling",
    "morphological",
    "selective"
]

for method in methods:

    (method_images_folder / method).mkdir(
        exist_ok=True
    )


# ==========================================
# 4. Select 10 reference documents
# ==========================================

reference_paths = sorted(
    reference_folder.glob("*.png")
)

if len(reference_paths) != 37:

    raise ValueError(
        f"Expected 37 reference images. "
        f"Found {len(reference_paths)}."
    )

random_generator = np.random.default_rng(123)

selected_indices = sorted(
    random_generator.choice(
        len(reference_paths),
        size=10,
        replace=False
    )
)

selected_paths = [
    reference_paths[index]
    for index in selected_indices
]


# ==========================================
# 5. Prepare OCR reference text drafts
# ==========================================

rows = []

for index, path in enumerate(
        selected_paths,
        start=1
):

    print(
        f"\nPreparing {index}/10: "
        f"{path.name}",
        flush=True
    )

    shutil.copy2(
        path,
        reference_images_folder / path.name
    )

    text_path = (
        reference_text_folder
        / f"{path.stem}.txt"
    )

    # Do not overwrite manually corrected text
    if not text_path.exists():

        with Image.open(path) as source:

            reference_image = source.convert("L")

            draft_text = pytesseract.image_to_string(
                reference_image,
                lang="eng",
                config=OCR_CONFIG
            )

        text_path.write_text(
            draft_text,
            encoding="utf-8"
        )

        print("Reference text draft generated.")

    else:

        print("Existing reference text preserved.")


    # ======================================
    # 6. Copy images from all five methods
    # ======================================

    for method in methods:

        source_path = (
            corrected_folder
            / method
            / path.name
        )

        if not source_path.exists():

            raise FileNotFoundError(
                f"Missing image: {source_path}"
            )

        destination_path = (
            method_images_folder
            / method
            / path.name
        )

        shutil.copy2(
            source_path,
            destination_path
        )

        print(f"Copied: {method}")

    rows.append({
        "filename": path.name,
        "reference_text": text_path.name
    })


# ==========================================
# 7. Save document selection manifest
# ==========================================

manifest_path = (
    output_folder
    / "ocr_manifest.csv"
)

with manifest_path.open(
        "w",
        newline="",
        encoding="utf-8"
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=[
            "filename",
            "reference_text"
        ]
    )

    writer.writeheader()
    writer.writerows(rows)


# ==========================================
# 8. Display summary
# ==========================================

print("\nOCR DATASET SUMMARY")

print(f"Selected documents: {len(rows)}")
print(f"Reference images: {len(rows)}")
print(f"Reference text drafts: {len(rows)}")
print(f"Method images: {len(rows) * len(methods)}")

print(f"\nOCR dataset saved to: {output_folder}")

print("\nIMPORTANT:")
print("Manually verify every reference text file")
print("against its shadow-free reference image")
print("before calculating CER.")

print("\nOCR dataset preparation completed.")
