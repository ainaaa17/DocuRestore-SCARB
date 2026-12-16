
from io import BytesIO
from pathlib import Path
from datetime import datetime
from zipfile import ZipFile, ZIP_DEFLATED

import re
import pandas as pd
from PIL import Image


# =========================================================
# SAFE FILE NAMING
# =========================================================

def safe_filename(filename):
    """
    Remove unsupported characters from a filename.
    """

    filename = str(filename).replace("\\", "/")
    filename = filename.split("/")[-1]

    stem = Path(filename).stem

    stem = re.sub(
        r"[^a-zA-Z0-9_-]",
        "_",
        stem
    )

    stem = stem.strip("_")

    return stem or "document"


def create_export_filename(
    original_filename,
    method,
    extension="png"
):
    """
    Create a descriptive restored document filename.
    """

    method_names = {
        "Uniform Brightening": "uniform",
        "Rolling-ball R10": "rolling_ball",
        "Morphological K11": "morphological",
        "Proposed SCARB": "scarb"
    }

    original_name = safe_filename(
        original_filename
    )

    method_name = method_names.get(
        method,
        safe_filename(method).lower()
    )

    extension = extension.lower().lstrip(".")

    return (
        f"{original_name}_{method_name}"
        f"_restored.{extension}"
    )


# =========================================================
# PNG AND JPEG EXPORT
# =========================================================

def export_image(image, image_format="PNG"):
    """
    Convert a PIL image into downloadable image bytes.
    """

    if not isinstance(image, Image.Image):
        raise TypeError(
            "The supplied image must be a PIL image."
        )

    image_format = image_format.upper()

    if image_format == "JPG":
        image_format = "JPEG"

    if image_format not in ["PNG", "JPEG"]:
        raise ValueError(
            "Supported image formats are PNG and JPEG."
        )

    buffer = BytesIO()

    if image_format == "JPEG":

        image.convert("RGB").save(
            buffer,
            format="JPEG",
            quality=95,
            optimize=True
        )

    else:

        image.save(
            buffer,
            format="PNG"
        )

    return buffer.getvalue()


# =========================================================
# SINGLE DOCUMENT PDF
# =========================================================

def export_pdf(image, resolution=150):
    """
    Export a single document image as a PDF.
    """

    if not isinstance(image, Image.Image):
        raise TypeError(
            "The supplied image must be a PIL image."
        )

    if resolution <= 0:
        raise ValueError(
            "Resolution must be greater than zero."
        )

    buffer = BytesIO()

    image.convert("RGB").save(
        buffer,
        format="PDF",
        resolution=resolution,
        title="DocuRestore Restored Document",
        author="DocuRestore"
    )

    return buffer.getvalue()


# =========================================================
# MULTI-PAGE PDF
# =========================================================

def export_multiple_pdf(images, resolution=150):
    """
    Combine multiple restored images into one PDF.
    """

    images = list(images)

    if not images:
        raise ValueError(
            "At least one image is required."
        )

    if resolution <= 0:
        raise ValueError(
            "Resolution must be greater than zero."
        )

    if not all(
        isinstance(image, Image.Image)
        for image in images
    ):
        raise TypeError(
            "All supplied images must be PIL images."
        )

    converted_images = [
        image.convert("RGB")
        for image in images
    ]

    buffer = BytesIO()

    converted_images[0].save(
        buffer,
        format="PDF",
        save_all=True,
        append_images=converted_images[1:],
        resolution=resolution,
        title="DocuRestore Batch Documents",
        author="DocuRestore"
    )

    return buffer.getvalue()


# =========================================================
# CSV EXPORT
# =========================================================

def export_csv(data):
    """
    Convert a DataFrame or records into CSV bytes.
    """

    if isinstance(data, pd.DataFrame):

        dataframe = data.copy()

    elif isinstance(data, dict):

        dataframe = pd.DataFrame([data])

    else:

        dataframe = pd.DataFrame(data)

    return dataframe.to_csv(
        index=False
    ).encode("utf-8-sig")


# =========================================================
# QUALITY EVALUATION REPORT
# =========================================================

def create_quality_report(
    filename,
    result,
    quality=None
):
    """
    Create a structured quality evaluation report.
    """

    report = {
        "Filename": filename,
        "Restoration Method": result["method"],
        "Width": result["width"],
        "Height": result["height"],
        "Resolution": result["resolution"],
        "Processing Time (seconds)": round(
            result["processing_time"],
            4
        ),
        "Soft Mask Coverage (%)": round(
            result["graphics_coverage"],
            4
        ),
        "Ground Truth Provided": (
            "Yes" if quality is not None else "No"
        ),
        "Export Date": datetime.now().strftime(
            "%Y-%m-%d %H:%M:%S"
        )
    }

    if quality is not None:

        report.update({
            "Original RMSE": round(
                quality["original_rmse"],
                4
            ),
            "Restored RMSE": round(
                quality["corrected_rmse"],
                4
            ),
            "Original SSIM": round(
                quality["original_ssim"],
                6
            ),
            "Restored SSIM": round(
                quality["corrected_ssim"],
                6
            ),
            "RMSE Improvement (%)": (
                round(
                    quality["rmse_improvement"],
                    4
                )
                if quality["rmse_improvement"]
                is not None
                else None
            ),
            "SSIM Improvement": round(
                quality["ssim_improvement"],
                6
            )
        })

    return pd.DataFrame([report])


# =========================================================
# ZIP EXPORT
# =========================================================

def export_zip(files):
    """
    Combine downloadable files into a ZIP archive.

    Expected input:
    [
        ("document1.png", image_bytes),
        ("document2.png", image_bytes)
    ]
    """

    if isinstance(files, dict):
        files = list(files.items())
    else:
        files = list(files)

    if not files:
        raise ValueError(
            "At least one file is required."
        )

    buffer = BytesIO()

    used_names = set()

    with ZipFile(
        buffer,
        mode="w",
        compression=ZIP_DEFLATED
    ) as archive:

        for filename, file_data in files:

            filename = str(filename).replace(
                "\\",
                "/"
            ).split("/")[-1]

            stem = safe_filename(filename)

            suffix = Path(filename).suffix.lower()

            suffix = re.sub(
                r"[^a-zA-Z0-9.]",
                "",
                suffix
            )

            clean_name = f"{stem}{suffix}"

            counter = 2

            while clean_name.lower() in used_names:

                clean_name = (
                    f"{stem}_{counter}{suffix}"
                )

                counter += 1

            used_names.add(clean_name.lower())

            if isinstance(file_data, str):

                file_data = file_data.encode(
                    "utf-8"
                )

            if not isinstance(
                file_data,
                (bytes, bytearray)
            ):

                raise TypeError(
                    "File content must be bytes or text."
                )

            archive.writestr(
                clean_name,
                file_data
            )

    return buffer.getvalue()


# =========================================================
# OCR TEXT EXPORT
# =========================================================

def export_text(text):
    """
    Convert extracted OCR text into a TXT file.
    """

    return str(text).encode("utf-8")


# =========================================================
# MIME TYPES
# =========================================================

def get_mime_type(extension):
    """
    Return the MIME type for Streamlit downloads.
    """

    extension = extension.lower().lstrip(".")

    mime_types = {
        "png": "image/png",
        "jpg": "image/jpeg",
        "jpeg": "image/jpeg",
        "pdf": "application/pdf",
        "csv": "text/csv",
        "zip": "application/zip",
        "txt": "text/plain"
    }

    return mime_types.get(
        extension,
        "application/octet-stream"
    )
