
from pathlib import Path

from docurestore.processing import (
    load_image,
    restore_document
)

from docurestore.ocr import (
    check_ocr_availability,
    extract_text,
    compare_ocr,
    create_ocr_summary,
    create_ocr_comparison_report
)


OUTPUT_FOLDER = Path(
    "ocr_engine_test_results"
)

OUTPUT_FOLDER.mkdir(
    exist_ok=True
)


def main():

    print("=" * 65)
    print("DOCURESTORE OCR ENGINE TEST")
    print("=" * 65)

    # -----------------------------------------------------
    # TEST 1: TESSERACT AVAILABILITY
    # -----------------------------------------------------

    print("\nTEST 1: TESSERACT AVAILABILITY")

    availability = check_ocr_availability()

    for key, value in availability.items():

        print(f"{key}: {value}")

    assert availability["available"], (
        availability["error"]
    )

    assert "eng" in availability["languages"]

    print("PASS: Tesseract availability")

    # -----------------------------------------------------
    # LOAD TEST DOCUMENT
    # -----------------------------------------------------

    filename = "13742.png"

    image_path = (
        Path("data")
        / "clean_dataset"
        / "final_test"
        / "img"
        / filename
    )

    original = load_image(
        str(image_path)
    )

    restoration = restore_document(
        original,
        "Proposed SCARB"
    )

    restored = restoration["corrected"]

    # -----------------------------------------------------
    # TEST 2: ORIGINAL IMAGE OCR
    # -----------------------------------------------------

    print("\nTEST 2: ORIGINAL IMAGE OCR")

    original_ocr = extract_text(original)

    print(
        create_ocr_summary(
            original_ocr
        ).to_string(index=False)
    )

    print("\nExtracted text preview:")

    print(original_ocr["text"][:500])

    assert isinstance(
        original_ocr["text"],
        str
    )

    print("\nPASS: Original image OCR")

    # -----------------------------------------------------
    # TEST 3: RESTORED IMAGE OCR
    # -----------------------------------------------------

    print("\nTEST 3: RESTORED IMAGE OCR")

    restored_ocr = extract_text(restored)

    print(
        create_ocr_summary(
            restored_ocr
        ).to_string(index=False)
    )

    print("\nExtracted text preview:")

    print(restored_ocr["text"][:500])

    assert restored_ocr["has_text"]

    print("\nPASS: Restored image OCR")

    # -----------------------------------------------------
    # TEST 4: OCR COMPARISON
    # -----------------------------------------------------

    print("\nTEST 4: OCR COMPARISON")

    comparison = compare_ocr(
        original,
        restored
    )

    report = create_ocr_comparison_report(
        comparison
    )

    print(report.to_string(index=False))

    change = comparison["confidence_change"]

    if change is not None:

        print(
            f"\nConfidence change: "
            f"{change:+.2f} percentage points"
        )

    else:

        print("\nConfidence change: unavailable")

    print(
        "Word count change:",
        comparison["word_count_change"]
    )

    assert len(report) == 2

    print("PASS: OCR comparison")

    # -----------------------------------------------------
    # TEST 5: WORD CONFIDENCE INFORMATION
    # -----------------------------------------------------

    print("\nTEST 5: WORD CONFIDENCE INFORMATION")

    word_details = restored_ocr["word_details"]

    print(
        word_details.head(10).to_string(
            index=False
        )
    )

    assert not word_details.empty

    assert word_details[
        "Confidence (%)"
    ].between(0, 100).all()

    print("PASS: Word confidence information")

    # -----------------------------------------------------
    # TEST 6: SAVE OCR RESULTS
    # -----------------------------------------------------

    print("\nTEST 6: SAVE OCR RESULTS")

    (
        OUTPUT_FOLDER / "original_text.txt"
    ).write_text(
        original_ocr["text"],
        encoding="utf-8"
    )

    (
        OUTPUT_FOLDER / "restored_text.txt"
    ).write_text(
        restored_ocr["text"],
        encoding="utf-8"
    )

    report.to_csv(
        OUTPUT_FOLDER / "ocr_comparison.csv",
        index=False
    )

    word_details.to_csv(
        OUTPUT_FOLDER / "word_confidence.csv",
        index=False
    )

    create_ocr_summary(
        restored_ocr
    ).to_csv(
        OUTPUT_FOLDER / "ocr_summary.csv",
        index=False
    )

    for file in sorted(
        OUTPUT_FOLDER.iterdir()
    ):

        print(
            f"Saved: {file.name} "
            f"({file.stat().st_size:,} bytes)"
        )

    print("PASS: OCR result export")

    # -----------------------------------------------------
    # TEST 7: BLANK IMAGE HANDLING
    # -----------------------------------------------------

    print("\nTEST 7: BLANK IMAGE HANDLING")

    from PIL import Image

    blank = Image.new(
        "L",
        (900, 1200),
        255
    )

    blank_result = extract_text(blank)

    assert blank_result["word_count"] == 0

    assert not blank_result["has_text"]

    assert (
        blank_result["average_confidence"]
        is None
    )

    print("PASS: Blank image handling")

    print("\n" + "=" * 65)

    print("ALL 7 OCR ENGINE TESTS PASSED")

    print("=" * 65)

    print("\nOutput folder:")

    print(OUTPUT_FOLDER.resolve())


if __name__ == "__main__":

    main()
