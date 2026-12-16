import csv
from pathlib import Path
from PIL import Image, ImageOps, ImageDraw

PROJECT_FOLDER = Path(__file__).resolve().parent

GT_FOLDER = (
    PROJECT_FOLDER
    / "data"
    / "clean_dataset"
    / "final_test"
    / "gt"
)

OUTPUT_FOLDER = PROJECT_FOLDER / "roi_evaluation"


def main():

    image_paths = sorted(GT_FOLDER.glob("*.png"))

    if len(image_paths) != 37:
        raise ValueError(
            f"Expected 37 ground truth images. "
            f"Found {len(image_paths)}."
        )

    OUTPUT_FOLDER.mkdir(exist_ok=True)

    thumbnail_width = 220
    thumbnail_height = 300
    cell_width = 240
    cell_height = 340

    columns = 5
    images_per_sheet = 10

    rows = []

    for start in range(
        0, len(image_paths), images_per_sheet
    ):

        batch = image_paths[
            start:start + images_per_sheet
        ]

        sheet = Image.new(
            "RGB",
            (columns * cell_width, 2 * cell_height),
            "white"
        )

        draw = ImageDraw.Draw(sheet)

        for index, path in enumerate(batch):

            with Image.open(path) as source:

                image = source.convert("RGB")

                width, height = image.size

                thumbnail = ImageOps.contain(
                    image,
                    (thumbnail_width, thumbnail_height)
                )

            col = index % columns
            row = index // columns

            x = col * cell_width
            y = row * cell_height

            image_x = (
                x + (cell_width - thumbnail.width) // 2
            )

            sheet.paste(
                thumbnail,
                (image_x, y + 25)
            )

            draw.text(
                (x + 10, y + 5),
                path.name,
                fill="black"
            )

            rows.append({
                "filename": path.name,
                "width": width,
                "height": height,
                "contains_graphics": "",
                "graphics_type": "",
                "notes": ""
            })

        sheet_number = (
            start // images_per_sheet + 1
        )

        output_path = (
            OUTPUT_FOLDER
            / f"contact_sheet_{sheet_number}.png"
        )

        sheet.save(output_path)

        print(f"Created: {output_path.name}")

    csv_path = (
        OUTPUT_FOLDER / "graphics_screening.csv"
    )

    with csv_path.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=[
                "filename",
                "width",
                "height",
                "contains_graphics",
                "graphics_type",
                "notes"
            ]
        )

        writer.writeheader()
        writer.writerows(rows)

    print("\nROI DATASET PREPARATION")
    print(f"Documents: {len(image_paths)}")
    print(
        f"Contact sheets: "
        f"{(len(image_paths) + images_per_sheet - 1) // images_per_sheet}"
    )
    print(f"Screening CSV: {csv_path.name}")
    print(f"Output folder: {OUTPUT_FOLDER}")
    print("\nPreparation completed successfully.")


if __name__ == "__main__":
    main()