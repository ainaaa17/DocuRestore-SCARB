
from pathlib import Path
from zipfile import ZipFile
from io import BytesIO

from PIL import Image
import pandas as pd

from docurestore.processing import (
    load_image,
    restore_document,
    evaluate_restoration
)

from docurestore.export import (
    create_export_filename,
    export_image,
    export_pdf,
    export_multiple_pdf,
    export_csv,
    create_quality_report,
    export_zip,
    export_text,
    get_mime_type
)


OUTPUT_FOLDER = Path("export_test_results")

OUTPUT_FOLDER.mkdir(
    parents=True,
    exist_ok=True
)


def save_file(filename, data):

    path = OUTPUT_FOLDER / filename

    path.write_bytes(data)

    print(
        f"Saved: {filename} "
        f"({len(data):,} bytes)"
    )


def main():

    print("=" * 65)
    print("DOCURESTORE EXPORT ENGINE TEST")
    print("=" * 65)

    filename = "13602.png"

    image = load_image(
        "data/clean_dataset/final_test/img/13602.png"
    )

    reference = load_image(
        "data/clean_dataset/final_test/gt/13602.png"
    )

    result = restore_document(
        image,
        "Proposed SCARB"
    )

    quality = evaluate_restoration(
        result,
        reference
    )

    corrected = result["corrected"]

    # -----------------------------------------------------
    # TEST 1: PNG
    # -----------------------------------------------------

    print("\nTEST 1: PNG EXPORT")

    png_data = export_image(
        corrected,
        "PNG"
    )

    png_name = create_export_filename(
        filename,
        result["method"],
        "png"
    )

    with Image.open(BytesIO(png_data)) as check:
        check.verify()

    save_file(png_name, png_data)

    print("PASS: PNG export")

    # -----------------------------------------------------
    # TEST 2: JPEG
    # -----------------------------------------------------

    print("\nTEST 2: JPEG EXPORT")

    jpeg_data = export_image(
        corrected,
        "JPEG"
    )

    with Image.open(BytesIO(jpeg_data)) as check:
        check.verify()

    save_file(
        "13602_scarb_restored.jpg",
        jpeg_data
    )

    print("PASS: JPEG export")

    # -----------------------------------------------------
    # TEST 3: SINGLE PDF
    # -----------------------------------------------------

    print("\nTEST 3: SINGLE PDF EXPORT")

    pdf_data = export_pdf(corrected)

    assert pdf_data.startswith(b"%PDF")

    save_file(
        "13602_scarb_restored.pdf",
        pdf_data
    )

    print("PASS: PDF file header")

    # -----------------------------------------------------
    # TEST 4: MULTI-PAGE PDF
    # -----------------------------------------------------

    print("\nTEST 4: MULTI-PAGE PDF EXPORT")

    multiple_pdf_data = export_multiple_pdf([
        image,
        corrected,
        reference
    ])

    assert multiple_pdf_data.startswith(b"%PDF")

    save_file(
        "document_comparison.pdf",
        multiple_pdf_data
    )

    print("PASS: Multi-page PDF file header")

    # -----------------------------------------------------
    # TEST 5: QUALITY REPORT
    # -----------------------------------------------------

    print("\nTEST 5: QUALITY REPORT")

    report = create_quality_report(
        filename,
        result,
        quality
    )

    csv_data = export_csv(report)

    checked_report = pd.read_csv(
        BytesIO(csv_data)
    )

    assert len(checked_report) == 1

    assert "Restored RMSE" in checked_report.columns

    save_file(
        "13602_quality_report.csv",
        csv_data
    )

    print("PASS: Quality report")

    print("\nQuality report preview:")

    print(report.T.to_string(header=False))

    # -----------------------------------------------------
    # TEST 6: ZIP EXPORT
    # -----------------------------------------------------

    print("\nTEST 6: ZIP EXPORT")

    zip_data = export_zip([
        (png_name, png_data),
        ("13602_quality_report.csv", csv_data),
        ("13602_scarb_restored.pdf", pdf_data)
    ])

    with ZipFile(BytesIO(zip_data)) as archive:

        assert len(archive.namelist()) == 3

        assert archive.testzip() is None

        print("ZIP contents:")

        for name in archive.namelist():
            print(" -", name)

    save_file(
        "docurestore_export.zip",
        zip_data
    )

    print("PASS: ZIP export")

    # -----------------------------------------------------
    # TEST 7: TEXT EXPORT
    # -----------------------------------------------------

    print("\nTEST 7: TEXT EXPORT")

    sample_text = (
        "DocuRestore OCR export test.\n"
        "This is sample text, not actual OCR output."
    )

    text_data = export_text(sample_text)

    assert text_data.decode("utf-8") == sample_text

    save_file(
        "ocr_export_test.txt",
        text_data
    )

    print("PASS: Text export")

    # -----------------------------------------------------
    # TEST 8: MIME TYPES
    # -----------------------------------------------------

    print("\nTEST 8: MIME TYPES")

    expected = {
        "png": "image/png",
        "jpg": "image/jpeg",
        "pdf": "application/pdf",
        "csv": "text/csv",
        "zip": "application/zip",
        "txt": "text/plain"
    }

    for extension, mime_type in expected.items():

        assert get_mime_type(extension) == mime_type

        print(
            extension,
            "->",
            get_mime_type(extension)
        )

    print("PASS: MIME types")

    # -----------------------------------------------------
    # TEST 9: REPORT WITHOUT GROUND TRUTH
    # -----------------------------------------------------

    print("\nTEST 9: REPORT WITHOUT GROUND TRUTH")

    no_gt_report = create_quality_report(
        filename,
        result
    )

    assert "Restored RMSE" not in no_gt_report.columns

    assert (
        no_gt_report.iloc[0]["Ground Truth Provided"]
        == "No"
    )

    print("PASS: Report without ground truth")

    # -----------------------------------------------------
    # FINAL SUMMARY
    # -----------------------------------------------------

    print("\n" + "=" * 65)
    print("ALL 9 EXPORT TESTS PASSED")
    print("=" * 65)

    print("\nOutput folder:")
    print(OUTPUT_FOLDER.resolve())


if __name__ == "__main__":
    main()
