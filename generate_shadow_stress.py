
import csv
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as ndi


# ==========================================
# 1. Project settings
# ==========================================

project_folder = Path(__file__).resolve().parent

reference_folder = (
    project_folder
    / "data"
    / "clean_dataset"
    / "final_test"
    / "gt"
)

output_folder = (
    project_folder
    / "data"
    / "shadow_stress"
)

image_folder = output_folder / "img"
ground_truth_folder = output_folder / "gt"

image_folder.mkdir(
    parents=True, exist_ok=True
)

ground_truth_folder.mkdir(
    parents=True, exist_ok=True
)


# ==========================================
# 2. Select 10 reference documents
# ==========================================

reference_paths = sorted(
    reference_folder.glob("*.png")
)

if len(reference_paths) != 37:
    raise ValueError(
        f"Expected 37 reference images. "
        f"Found {len(reference_paths)}."
    )

random_generator = np.random.default_rng(42)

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
# 3. Define shadow strengths
# ==========================================

shadow_levels = {
    "mild": 0.25,
    "moderate": 0.50,
    "severe": 0.75
}


# ==========================================
# 4. Generate diagonal shadow mask
# ==========================================

def create_shadow_mask(height, width):

    y, x = np.mgrid[
        0:height,
        0:width
    ]

    x = x / max(width - 1, 1)
    y = y / max(height - 1, 1)

    diagonal = x + y

    mask = (
        (diagonal >= 0.65)
        & (diagonal <= 1.25)
    ).astype(np.float32)

    sigma = max(
        1.0,
        min(height, width) * 0.02
    )

    mask = ndi.gaussian_filter(
        mask,
        sigma=sigma
    )

    return np.clip(mask, 0, 1)


# ==========================================
# 5. Apply artificial shadow
# ==========================================

def apply_shadow(
        reference,
        shadow_mask,
        strength
):

    illumination = (
        1.0 - strength * shadow_mask
    )

    shadowed = reference * illumination

    return np.clip(
        shadowed, 0, 255
    )


# ==========================================
# 6. Generate stress test images
# ==========================================

rows = []

for index, path in enumerate(
        selected_paths,
        start=1
):

    print(
        f"\nDocument {index}/10: "
        f"{path.name}"
    )

    with Image.open(path) as source:

        reference = np.asarray(
            source.convert("L"),
            dtype=np.float32
        )

    height, width = reference.shape

    shadow_mask = create_shadow_mask(
        height,
        width
    )

    for level, strength in shadow_levels.items():

        shadowed = apply_shadow(
            reference,
            shadow_mask,
            strength
        )

        filename = (
            f"{path.stem}_{level}.png"
        )

        shadow_image = Image.fromarray(
            np.rint(shadowed).astype(np.uint8)
        )

        reference_image = Image.fromarray(
            reference.astype(np.uint8)
        )

        shadow_image.save(
            image_folder / filename
        )

        reference_image.save(
            ground_truth_folder / filename
        )

        rows.append({
            "filename": filename,
            "source_document": path.name,
            "shadow_level": level,
            "shadow_strength": strength
        })

        print(
            f"Generated: {filename} "
            f"| Strength: {strength:.2f}"
        )


# ==========================================
# 7. Save experiment manifest
# ==========================================

manifest_path = (
    output_folder
    / "shadow_stress_manifest.csv"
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
            "source_document",
            "shadow_level",
            "shadow_strength"
        ]
    )

    writer.writeheader()
    writer.writerows(rows)


# ==========================================
# 8. Display summary
# ==========================================

print("\nCONTROLLED SHADOW DATASET")

print(
    f"Reference documents: "
    f"{len(selected_paths)}"
)

print(
    f"Shadow severity levels: "
    f"{len(shadow_levels)}"
)

print(
    f"Generated shadow images: "
    f"{len(rows)}"
)

print(
    f"Generated matching references: "
    f"{len(rows)}"
)

print(f"\nDataset saved to: {output_folder}")

print(f"Manifest saved to: {manifest_path}")

print(
    "\nShadow stress dataset "
    "generated successfully."
)
