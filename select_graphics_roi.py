import csv
from pathlib import Path

import cv2

PROJECT = Path(__file__).resolve().parent

GT_FOLDER = (
    PROJECT / "data" / "clean_dataset"
    / "final_test" / "gt"
)

OUTPUT_FOLDER = PROJECT / "roi_evaluation"
PREVIEW_FOLDER = OUTPUT_FOLDER / "roi_previews"

SELECTED_DOCUMENTS = {
    "13592.png": ("photograph", 3),
    "13602.png": ("pie_chart", 1),
    "13625.png": ("photograph", 3),
    "13880.png": ("shaded_box", 1),
    "13957.png": ("shaded_box", 1),
    "13959.png": ("shaded_box", 1),
    "13979.png": ("shaded_box", 1)
}


def main():

    OUTPUT_FOLDER.mkdir(exist_ok=True)
    PREVIEW_FOLDER.mkdir(exist_ok=True)

    rows = []

    print("GRAPHICAL ROI SELECTION")

    for index, (filename, info) in enumerate(
        SELECTED_DOCUMENTS.items(), start=1
    ):

        graphics_type, expected_count = info

        image = cv2.imread(
            str(GT_FOLDER / filename)
        )

        if image is None:
            raise ValueError(
                f"Cannot read {filename}"
            )

        height, width = image.shape[:2]

        scale = min(
            1000 / width,
            750 / height,
            1.0
        )

        display = cv2.resize(
            image,
            (
                round(width * scale),
                round(height * scale)
            )
        )

        scale_x = display.shape[1] / width
        scale_y = display.shape[0] / height

        marked_display = display.copy()
        preview = image.copy()

        print(f"\nDocument {index}/7: {filename}")
        print(f"Type: {graphics_type}")
        print(f"Required regions: {expected_count}")

        roi_id = 1

        while roi_id <= expected_count:

            window = (
                f"{filename} | "
                f"Select ROI {roi_id}/{expected_count}"
            )

            print(
                f"Select ROI {roi_id}/{expected_count}",
                flush=True
            )

            x, y, w, h = cv2.selectROI(
                window,
                marked_display,
                showCrosshair=True,
                fromCenter=False
            )

            cv2.destroyAllWindows()

            if w == 0 or h == 0:

                print("No region selected. Try again.")
                continue

            x1 = max(0, round(x / scale_x))
            y1 = max(0, round(y / scale_y))

            x2 = min(
                width,
                round((x + w) / scale_x)
            )

            y2 = min(
                height,
                round((y + h) / scale_y)
            )

            if x2 - x1 < 7 or y2 - y1 < 7:

                print("Region too small. Try again.")
                continue

            rows.append({
                "filename": filename,
                "roi_id": roi_id,
                "graphics_type": graphics_type,
                "x1": x1,
                "y1": y1,
                "x2": x2,
                "y2": y2
            })

            # Green rectangle on selection window
            cv2.rectangle(
                marked_display,
                (x, y),
                (x + w - 1, y + h - 1),
                (0, 255, 0),
                2
            )

            cv2.putText(
                marked_display,
                f"ROI {roi_id}",
                (x, max(15, y - 5)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 150, 0),
                2
            )

            # Red rectangle on saved preview
            cv2.rectangle(
                preview,
                (x1, y1),
                (x2 - 1, y2 - 1),
                (0, 0, 255),
                3
            )

            cv2.putText(
                preview,
                f"ROI {roi_id}",
                (x1, max(20, y1 - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 0, 255),
                2
            )

            print(
                f"ROI {roi_id} SAVED: "
                f"({x1}, {y1}) - ({x2}, {y2})",
                flush=True
            )

            roi_id += 1

        # Show all confirmed rectangles
        review_window = (
            f"Completed - {filename} "
            f"- Press any key"
        )

        cv2.imshow(
            review_window,
            marked_display
        )

        print(
            "All regions selected. "
            "Press any key to continue.",
            flush=True
        )

        cv2.waitKey(0)
        cv2.destroyAllWindows()

        cv2.imwrite(
            str(PREVIEW_FOLDER / filename),
            preview
        )

        print(f"Completed: {filename}")

    csv_path = (
        OUTPUT_FOLDER / "graphics_roi_manifest.csv"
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
                "roi_id",
                "graphics_type",
                "x1",
                "y1",
                "x2",
                "y2"
            ]
        )

        writer.writeheader()
        writer.writerows(rows)

    print("\nGRAPHICAL ROI SUMMARY")
    print(f"Selected documents: {len(SELECTED_DOCUMENTS)}")
    print(f"Total ROIs: {len(rows)}")
    print(f"Manifest: {csv_path}")
    print(f"Previews: {PREVIEW_FOLDER}")

    print("\nROI selection completed successfully.")


if __name__ == "__main__":
    main()