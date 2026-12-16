
import os
import time
import json

from pathlib import Path
from unittest.mock import patch

import pandas as pd

from docurestore.ai_service import (
    check_ai_availability,
    summarise_document,
    extract_key_information,
    ask_document_question,
    correct_ocr_text,
    translate_document,
    generate_ai_response,
    validate_document_text,
    format_ai_error,
    MAX_INPUT_CHARACTERS
)


# =========================================================
# CONFIGURATION
# =========================================================

OUTPUT_DIR = Path("ai_service_test_results")

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

REQUEST_DELAY = 15

test_results = []
ai_results = []


# =========================================================
# SAMPLE DOCUMENT
# =========================================================

SAMPLE_DOCUMENT = """
DocuRestore Project Progress Report

Date: 13 December 2026

DocuRestore is a document restoration prototype
developed for the CSC649 course.

The system removes unwanted shadows from document
images using classical image processing techniques.

Four restoration methods are supported:
Uniform Brightening, Rolling-ball R10,
Morphological K11 and Proposed SCARB.

SCARB stands for Selective Content-Aware
Rolling-Ball Correction.

The research evaluation includes 37 test images
and 11 manually selected graphical regions.

The proposed method reduced mean full-image RMSE
by 7.35 percent compared with standard rolling-ball
correction.

The system also supports batch processing,
OCR extraction and document export.

The AI Assistant is an additional feature for
document understanding and is not part of the
shadow removal algorithm.
"""


OCR_SAMPLE = """
DocuRestore is a docurnent restoration systern.

The systern rernoves unwanted shadows frorn
docurnent irnages using classical irnage processing.

The experirnent includes 37 test irnages.

The report was prepared on 13 Decernber 2026.
"""


# =========================================================
# TEST HELPERS
# =========================================================

def record_test(name, passed, details=""):

    status = "PASS" if passed else "FAIL"

    test_results.append({
        "Test": name,
        "Status": status,
        "Details": details
    })

    print(f"{status}: {name}")

    if details:
        print(details)


def run_ai_test(name, function, filename):

    print("\n" + "-" * 65)
    print(name)
    print("-" * 65)

    try:

        result = function()

        passed = (
            result.get("success", False)
            and bool(result.get("response", "").strip())
        )

        ai_results.append(result)

        if passed:

            print("\nAI response:\n")
            print(result["response"])

            print(
                "\nProcessing time:",
                round(result["processing_time"], 4),
                "seconds"
            )

            print(
                "Total tokens:",
                result.get("total_tokens")
            )

            print(
                "Possibly truncated:",
                result.get("possibly_truncated")
            )

            output_file = OUTPUT_DIR / filename

            output_file.write_text(
                result["response"],
                encoding="utf-8"
            )

            record_test(
                name,
                True,
                f"Saved: {output_file.name}"
            )

        else:

            record_test(
                name,
                False,
                result.get("error", "Unknown error")
            )

    except Exception as error:

        record_test(
            name,
            False,
            type(error).__name__
        )

    print(
        f"\nWaiting {REQUEST_DELAY} seconds "
        "before the next API request..."
    )

    time.sleep(REQUEST_DELAY)


def run_validation_test(name, function):

    try:

        function()

        record_test(
            name,
            False,
            "Expected a validation error."
        )

    except ValueError as error:

        record_test(
            name,
            True,
            str(error)
        )


# =========================================================
# START TESTING
# =========================================================

print("=" * 65)
print("DOCURESTORE AI SERVICE ENGINE TEST")
print("=" * 65)


# =========================================================
# TEST 1: API AVAILABILITY
# =========================================================

print("\nTEST 1: API AVAILABILITY")

availability = check_ai_availability()

for key, value in availability.items():
    print(f"{key}: {value}")

record_test(
    "API configuration",
    availability["available"]
)

if not availability["available"]:
    raise SystemExit(1)


# =========================================================
# TEST 2: SUMMARISATION
# =========================================================

run_ai_test(
    "TEST 2: Document summarisation",
    lambda: summarise_document(SAMPLE_DOCUMENT),
    "document_summary.txt"
)


# =========================================================
# TEST 3: KEY INFORMATION
# =========================================================

run_ai_test(
    "TEST 3: Key information extraction",
    lambda: extract_key_information(SAMPLE_DOCUMENT),
    "key_information.txt"
)


# =========================================================
# TEST 4: DOCUMENT QUESTION ANSWERING
# =========================================================

run_ai_test(
    "TEST 4: Document question answering",
    lambda: ask_document_question(
        SAMPLE_DOCUMENT,
        "How many test images and graphical regions "
        "were included in the research evaluation?"
    ),
    "question_answer.txt"
)


# =========================================================
# TEST 5: OCR TEXT CORRECTION
# =========================================================

run_ai_test(
    "TEST 5: OCR text correction",
    lambda: correct_ocr_text(OCR_SAMPLE),
    "corrected_ocr_text.txt"
)


# =========================================================
# TEST 6: TRANSLATION
# =========================================================

run_ai_test(
    "TEST 6: Malay translation",
    lambda: translate_document(
        SAMPLE_DOCUMENT,
        "Malay"
    ),
    "malay_translation.txt"
)


# =========================================================
# TEST 7: UNANSWERABLE QUESTION
# =========================================================

run_ai_test(
    "TEST 7: Missing information handling",
    lambda: ask_document_question(
        SAMPLE_DOCUMENT,
        "What was the total financial budget "
        "allocated to the DocuRestore project?"
    ),
    "missing_information_answer.txt"
)


# =========================================================
# TEST 8: EMPTY DOCUMENT
# =========================================================

print("\nTEST 8: EMPTY DOCUMENT")

run_validation_test(
    "Empty document validation",
    lambda: validate_document_text("   ")
)


# =========================================================
# TEST 9: EXCESSIVE DOCUMENT LENGTH
# =========================================================

print("\nTEST 9: EXCESSIVE DOCUMENT LENGTH")

run_validation_test(
    "Document length validation",
    lambda: validate_document_text(
        "A" * (MAX_INPUT_CHARACTERS + 1)
    )
)


# =========================================================
# TEST 10: EMPTY QUESTION
# =========================================================

print("\nTEST 10: EMPTY QUESTION")

run_validation_test(
    "Empty question validation",
    lambda: ask_document_question(
        SAMPLE_DOCUMENT,
        ""
    )
)


# =========================================================
# TEST 11: UNSUPPORTED TASK
# =========================================================

print("\nTEST 11: UNSUPPORTED TASK")

run_validation_test(
    "Unsupported task validation",
    lambda: generate_ai_response(
        SAMPLE_DOCUMENT,
        "Invalid Task"
    )
)


# =========================================================
# TEST 12: UNSUPPORTED LANGUAGE
# =========================================================

print("\nTEST 12: UNSUPPORTED LANGUAGE")

run_validation_test(
    "Unsupported language validation",
    lambda: translate_document(
        SAMPLE_DOCUMENT,
        "Invalid Language"
    )
)


# =========================================================
# TEST 13: MISSING API KEY
# =========================================================

print("\nTEST 13: MISSING API KEY")

with patch.dict(
    os.environ,
    {"GEMINI_API_KEY": ""}
):

    missing_key_status = check_ai_availability()

    record_test(
        "Missing API key detection",
        not missing_key_status["available"],
        missing_key_status["message"]
    )


# =========================================================
# TEST 14: API ERROR HANDLING
# =========================================================

print("\nTEST 14: API ERROR HANDLING")


class SimulatedAPIError(Exception):

    def __init__(self, code):

        self.code = code


error_cases = {
    400: "invalid",
    403: "denied",
    404: "unavailable",
    429: "quota",
    503: "temporarily unavailable"
}

error_checks = []

for code, expected_text in error_cases.items():

    message = format_ai_error(
        SimulatedAPIError(code)
    )

    passed = expected_text in message.lower()

    error_checks.append(passed)

    print(f"{code}: {message}")

record_test(
    "API error message handling",
    all(error_checks)
)


# =========================================================
# SAVE TEST RESULTS
# =========================================================

print("\n" + "=" * 65)
print("SAVING TEST RESULTS")
print("=" * 65)

test_df = pd.DataFrame(test_results)

test_df.to_csv(
    OUTPUT_DIR / "ai_test_summary.csv",
    index=False
)

metrics = []

for result in ai_results:

    metrics.append({
        "Task": result.get("task"),
        "Success": result.get("success"),
        "Model": result.get("model"),
        "Processing Time (s)": result.get(
            "processing_time"
        ),
        "Input Characters": result.get(
            "input_characters"
        ),
        "Output Characters": result.get(
            "output_characters"
        ),
        "Input Tokens": result.get(
            "input_tokens"
        ),
        "Output Tokens": result.get(
            "output_tokens"
        ),
        "Total Tokens": result.get(
            "total_tokens"
        ),
        "Possibly Truncated": result.get(
            "possibly_truncated"
        ),
        "Error": result.get("error")
    })

metrics_df = pd.DataFrame(metrics)

metrics_df.to_csv(
    OUTPUT_DIR / "ai_processing_metrics.csv",
    index=False
)

with open(
    OUTPUT_DIR / "ai_responses.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        ai_results,
        file,
        indent=4,
        ensure_ascii=False,
        default=str
    )


# =========================================================
# FINAL SUMMARY
# =========================================================

passed_count = sum(
    item["Status"] == "PASS"
    for item in test_results
)

failed_count = len(test_results) - passed_count

print("\n" + "=" * 65)
print("FINAL TEST SUMMARY")
print("=" * 65)

print(
    test_df[["Test", "Status"]].to_string(
        index=False
    )
)

print("\nTotal tests:", len(test_results))
print("Passed:", passed_count)
print("Failed:", failed_count)

if failed_count == 0:

    print("\nALL 14 FUNCTIONAL AI SERVICE TESTS PASSED")

else:

    print("\nSOME TESTS REQUIRE ATTENTION")

print(
    "\nAI response content still requires "
    "manual verification."
)

print("\nOutput folder:")
print(OUTPUT_DIR.resolve())

raise SystemExit(0 if failed_count == 0 else 1)
