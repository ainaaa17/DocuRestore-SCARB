
import os
import time
import shutil

from pathlib import Path

import numpy as np
import pandas as pd
import pytesseract

from PIL import Image, ImageOps
from pytesseract import Output


# =========================================================
# 1. OCR CONFIGURATION
# =========================================================

DEFAULT_LANGUAGE = "eng"

DEFAULT_PSM = 3

OCR_MODES = {
    "Automatic Page Layout": 3,
    "Single Column": 4,
    "Single Text Block": 6,
    "Sparse Text": 11
}


# =========================================================
# 2. LOCATE TESSERACT
# =========================================================

def configure_tesseract():

    candidates = [
        os.environ.get("TESSERACT_CMD"),
        shutil.which("tesseract"),
        r"C:\Program Files\Tesseract-OCR\tesseract.exe",
        r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
        str(
            Path.home()
            / "AppData"
            / "Local"
            / "Programs"
            / "Tesseract-OCR"
            / "tesseract.exe"
        )
    ]

    for candidate in candidates:

        if candidate and Path(candidate).is_file():

            pytesseract.pytesseract.tesseract_cmd = (
                str(candidate)
            )

            return str(candidate)

    raise RuntimeError(
        "Tesseract executable could not be found. "
        "Please check your Tesseract installation."
    )


# =========================================================
# 3. CHECK OCR AVAILABILITY
# =========================================================

def check_ocr_availability():

    try:

        executable = configure_tesseract()

        version = str(
            pytesseract.get_tesseract_version()
        )

        languages = pytesseract.get_languages(
            config=""
        )

        return {
            "available": True,
            "version": version,
            "executable": executable,
            "languages": languages,
            "error": ""
        }

    except Exception as error:

        return {
            "available": False,
            "version": "",
            "executable": "",
            "languages": [],
            "error": str(error)
        }


# =========================================================
# 4. PREPARE IMAGE
# =========================================================

def prepare_ocr_image(image):

    if isinstance(image, Image.Image):

        prepared = image.copy()

    elif isinstance(image, np.ndarray):

        pixels = np.clip(
            image,
            0,
            255
        ).astype(np.uint8)

        prepared = Image.fromarray(pixels)

    else:

        raise TypeError(
            "OCR requires a PIL image "
            "or NumPy image array."
        )

    prepared = ImageOps.exif_transpose(
        prepared
    )

    if (
        prepared.mode in ("RGBA", "LA")
        or "transparency" in prepared.info
    ):

        rgba = prepared.convert("RGBA")

        background = Image.new(
            "RGBA",
            rgba.size,
            "white"
        )

        background.alpha_composite(rgba)

        prepared = background.convert("RGB")

    return prepared.convert("L")


# =========================================================
# 5. BUILD OCR CONFIGURATION
# =========================================================

def build_ocr_config(psm=DEFAULT_PSM):

    if psm not in OCR_MODES.values():

        raise ValueError(
            "Unsupported page segmentation mode."
        )

    return f"--oem 3 --psm {psm}"


# =========================================================
# 6. WORD-LEVEL OCR INFORMATION
# =========================================================

def extract_word_information(data):

    rows = []

    for index in range(len(data["text"])):

        text = str(
            data["text"][index]
        ).strip()

        try:

            confidence = float(
                data["conf"][index]
            )

        except (ValueError, TypeError):

            continue

        if not text or confidence < 0:

            continue

        rows.append({
            "Word": text,
            "Confidence (%)": confidence,
            "Left": int(data["left"][index]),
            "Top": int(data["top"][index]),
            "Width": int(data["width"][index]),
            "Height": int(data["height"][index]),
            "Block": int(data["block_num"][index]),
            "Paragraph": int(data["par_num"][index]),
            "Line": int(data["line_num"][index])
        })

    columns = [
        "Word",
        "Confidence (%)",
        "Left",
        "Top",
        "Width",
        "Height",
        "Block",
        "Paragraph",
        "Line"
    ]

    return pd.DataFrame(
        rows,
        columns=columns
    )


# =========================================================
# 7. MAIN OCR EXTRACTION
# =========================================================

def extract_text(
    image,
    language=DEFAULT_LANGUAGE,
    psm=DEFAULT_PSM
):

    availability = check_ocr_availability()

    if not availability["available"]:

        raise RuntimeError(
            availability["error"]
        )

    if language not in availability["languages"]:

        raise ValueError(
            f"OCR language '{language}' "
            "is not installed."
        )

    prepared = prepare_ocr_image(image)

    config = build_ocr_config(psm)

    start_time = time.perf_counter()

    # Extract readable text

    text = pytesseract.image_to_string(
        prepared,
        lang=language,
        config=config,
        timeout=120
    ).strip()

    # Extract word-level confidence information

    data = pytesseract.image_to_data(
        prepared,
        lang=language,
        config=config,
        output_type=Output.DICT,
        timeout=120
    )

    processing_time = (
        time.perf_counter() - start_time
    )

    word_details = extract_word_information(
        data
    )

    word_count = len(text.split())

    character_count = len(text)

    line_count = len([
        line for line in text.splitlines()
        if line.strip()
    ])

    if word_details.empty:

        average_confidence = None

        high_confidence_words = 0

        medium_confidence_words = 0

        low_confidence_words = 0

    else:

        confidence = word_details[
            "Confidence (%)"
        ]

        average_confidence = float(
            confidence.mean()
        )

        high_confidence_words = int(
            (confidence >= 80).sum()
        )

        medium_confidence_words = int(
            (
                (confidence >= 50)
                & (confidence < 80)
            ).sum()
        )

        low_confidence_words = int(
            (confidence < 50).sum()
        )

    return {
        "text": text,
        "word_count": word_count,
        "character_count": character_count,
        "line_count": line_count,
        "average_confidence": average_confidence,
        "high_confidence_words":
            high_confidence_words,
        "medium_confidence_words":
            medium_confidence_words,
        "low_confidence_words":
            low_confidence_words,
        "processing_time": processing_time,
        "language": language,
        "psm": psm,
        "width": prepared.width,
        "height": prepared.height,
        "word_details": word_details,
        "has_text": bool(text)
    }


# =========================================================
# 8. COMPARE ORIGINAL AND RESTORED OCR
# =========================================================

def compare_ocr(
    original_image,
    restored_image,
    language=DEFAULT_LANGUAGE,
    psm=DEFAULT_PSM
):

    original_result = extract_text(
        original_image,
        language,
        psm
    )

    restored_result = extract_text(
        restored_image,
        language,
        psm
    )

    original_confidence = original_result[
        "average_confidence"
    ]

    restored_confidence = restored_result[
        "average_confidence"
    ]

    if (
        original_confidence is not None
        and restored_confidence is not None
    ):

        confidence_change = (
            restored_confidence
            - original_confidence
        )

    else:

        confidence_change = None

    word_count_change = (
        restored_result["word_count"]
        - original_result["word_count"]
    )

    character_count_change = (
        restored_result["character_count"]
        - original_result["character_count"]
    )

    return {
        "original": original_result,
        "restored": restored_result,
        "confidence_change": confidence_change,
        "word_count_change": word_count_change,
        "character_count_change":
            character_count_change
    }


# =========================================================
# 9. CREATE OCR SUMMARY REPORT
# =========================================================

def create_ocr_summary(result):

    confidence = result[
        "average_confidence"
    ]

    return pd.DataFrame([{
        "Language": result["language"],
        "Page Segmentation Mode": result["psm"],
        "Resolution": (
            f'{result["width"]} x '
            f'{result["height"]}'
        ),
        "Word Count": result["word_count"],
        "Character Count": result["character_count"],
        "Line Count": result["line_count"],
        "Average OCR Confidence (%)": (
            round(confidence, 2)
            if confidence is not None
            else None
        ),
        "High Confidence Words":
            result["high_confidence_words"],
        "Medium Confidence Words":
            result["medium_confidence_words"],
        "Low Confidence Words":
            result["low_confidence_words"],
        "Processing Time (s)": round(
            result["processing_time"],
            4
        )
    }])


# =========================================================
# 10. CREATE OCR COMPARISON REPORT
# =========================================================

def create_ocr_comparison_report(comparison):

    rows = []

    for key, label in [
        ("original", "Original"),
        ("restored", "Restored")
    ]:

        result = comparison[key]

        confidence = result[
            "average_confidence"
        ]

        rows.append({
            "Image": label,
            "Word Count": result["word_count"],
            "Character Count":
                result["character_count"],
            "Line Count": result["line_count"],
            "Average Confidence (%)": (
                round(confidence, 2)
                if confidence is not None
                else None
            ),
            "High Confidence Words":
                result["high_confidence_words"],
            "Low Confidence Words":
                result["low_confidence_words"],
            "Processing Time (s)": round(
                result["processing_time"],
                4
            )
        })

    return pd.DataFrame(rows)
