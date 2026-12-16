
import hashlib

from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from docurestore.config import METHODS

from docurestore.processing import (
    load_image,
    restore_document
)

from docurestore.ocr import (
    OCR_MODES,
    check_ocr_availability,
    prepare_ocr_image,
    extract_text,
    compare_ocr,
    create_ocr_summary,
    create_ocr_comparison_report
)


# =========================================================
# CONFIGURATION
# =========================================================

MAX_MEGAPIXELS = 5

LANGUAGE_NAMES = {
    "eng": "English",
    "msa": "Malay",
    "chi_sim": "Simplified Chinese",
    "chi_tra": "Traditional Chinese",
    "jpn": "Japanese",
    "kor": "Korean",
    "ara": "Arabic",
    "tam": "Tamil"
}


# =========================================================
# SESSION STATE
# =========================================================

def initialise_state():

    defaults = {
        "ocr_signature": None,
        "ocr_result": None,
        "ocr_comparison": None,
        "ocr_filename": "",
        "ocr_applied_method": "",
        "ocr_settings": None,
        "ocr_original_image": None,
        "ocr_restored_image": None
    }

    for key, value in defaults.items():

        if key not in st.session_state:

            st.session_state[key] = value


def clear_results():

    st.session_state.ocr_result = None

    st.session_state.ocr_comparison = None

    st.session_state.ocr_settings = None

    st.session_state.ocr_original_image = None

    st.session_state.ocr_restored_image = None

    st.session_state.pop(
        "ocr_editable_text",
        None
    )


# =========================================================
# IMAGE IDENTIFICATION
# =========================================================

def image_signature(image):

    prepared = prepare_ocr_image(image)

    pixels = np.asarray(prepared)

    return (
        prepared.size,
        hashlib.sha256(
            pixels.tobytes()
        ).hexdigest()
    )


# =========================================================
# OCR METRICS
# =========================================================

def display_metrics(result):

    confidence = result["average_confidence"]

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Word Count",
        f'{result["word_count"]:,}'
    )

    c2.metric(
        "OCR Confidence",
        (
            f"{confidence:.2f}%"
            if confidence is not None
            else "N/A"
        )
    )

    c3.metric(
        "Character Count",
        f'{result["character_count"]:,}'
    )

    c4, c5, c6 = st.columns(3)

    c4.metric(
        "Text Lines",
        result["line_count"]
    )

    c5.metric(
        "Processing Time",
        f'{result["processing_time"]:.3f} s'
    )

    c6.metric(
        "Resolution",
        f'{result["width"]} x {result["height"]}'
    )

    st.caption(
        "These measurements describe the raw OCR "
        "output before manual text editing."
    )


# =========================================================
# EDITABLE TEXT AND DOWNLOAD
# =========================================================

def display_extracted_text(result, filename):

    st.subheader("Extracted Text")

    if not result["has_text"]:

        st.warning(
            "No readable text was detected. "
            "Try another page layout or restore "
            "the document before extracting text."
        )

    if "ocr_editable_text" not in st.session_state:

        st.session_state.ocr_editable_text = (
            result["text"]
        )

    edited_text = st.text_area(
        "Review and edit extracted text",
        height=400,
        key="ocr_editable_text"
    )

    st.caption(
        f"Edited text: {len(edited_text.split())} words | "
        f"{len(edited_text)} characters"
    )

    stem = Path(filename).stem

    c1, c2 = st.columns(2)

    with c1:

        st.download_button(
            "Download Edited Text",
            data=edited_text.encode("utf-8"),
            file_name=f"{stem}_ocr_text.txt",
            mime="text/plain",
            use_container_width=True,
            key="ocr_edited_download"
        )

    with c2:

        st.download_button(
            "Download Original OCR Output",
            data=result["text"].encode("utf-8"),
            file_name=f"{stem}_raw_ocr.txt",
            mime="text/plain",
            use_container_width=True,
            key="ocr_raw_download"
        )


    def send_text_to_ai():

        st.session_state["ai_document"] = {
            "filename": filename,
            "text": edited_text,
            "source": "OCR Extraction"
        }

        st.session_state["ai_source_selector"] = (
            "Import from OCR"
        )

        st.session_state["ai_input_signature"] = None

        st.session_state["ai_result"] = None

        st.session_state["ai_result_metadata"] = None

        st.session_state["ai_consent"] = False

        st.session_state["navigation"] = (
            "AI Assistant"
        )

    st.button(
        "Send Text to AI Assistant",
        type="primary",
        use_container_width=True,
        disabled=not bool(edited_text.strip()),
        key="ocr_send_ai",
        on_click=send_text_to_ai
    )


    st.caption(
        "OCR text may contain recognition errors. "
        "Review important names, numbers and "
        "document information before using it."
    )


# =========================================================
# CONFIDENCE ANALYSIS
# =========================================================

def display_confidence(result, filename):

    st.subheader("Word Confidence Analysis")

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "High Confidence",
        result["high_confidence_words"]
    )

    c2.metric(
        "Medium Confidence",
        result["medium_confidence_words"]
    )

    c3.metric(
        "Low Confidence",
        result["low_confidence_words"]
    )

    confidence_data = pd.DataFrame({
        "Category": [
            "High (80–100%)",
            "Medium (50–<80%)",
            "Low (<50%)"
        ],
        "Words": [
            result["high_confidence_words"],
            result["medium_confidence_words"],
            result["low_confidence_words"]
        ]
    })

    category_order = [
        "High (80–100%)",
        "Medium (50–<80%)",
        "Low (<50%)"
    ]

    base = alt.Chart(confidence_data).encode(
        x=alt.X(
            "Category:N",
            sort=category_order,
            axis=alt.Axis(
                title=None,
                labelAngle=0,
                labelLimit=160
            )
        ),
        y=alt.Y(
            "Words:Q",
            title="Number of Words",
            scale=alt.Scale(zero=True)
        )
    )

    bars = base.mark_bar(
        cornerRadiusTopLeft=5,
        cornerRadiusTopRight=5
    ).encode(
        color=alt.Color(
            "Category:N",
            scale=alt.Scale(
                domain=category_order,
                range=[
                    "#34D399",
                    "#FBBF24",
                    "#F87171"
                ]
            ),
            legend=None
        ),
        tooltip=[
            "Category:N",
            "Words:Q"
        ]
    )

    labels = base.mark_text(
        dy=-8,
        fontSize=13,
        fontWeight="bold",
        color="#E5E7EB"
    ).encode(
        text="Words:Q"
    )

    st.altair_chart(
        (bars + labels).properties(height=300),
        use_container_width=True
    )

    word_details = result["word_details"]

    if word_details.empty:

        st.info(
            "No word-level confidence "
            "information is available."
        )

        return

    st.markdown("**Recognised Words**")

    confidence_filter = st.selectbox(
        "Filter words by confidence",
        [
            "All Words",
            "High Confidence",
            "Medium Confidence",
            "Low Confidence"
        ],
        key="ocr_confidence_filter"
    )

    filtered = word_details.copy()

    confidence = filtered["Confidence (%)"]

    if confidence_filter == "High Confidence":

        filtered = filtered[confidence >= 80]

    elif confidence_filter == "Medium Confidence":

        filtered = filtered[
            (confidence >= 50)
            & (confidence < 80)
        ]

    elif confidence_filter == "Low Confidence":

        filtered = filtered[confidence < 50]

    st.dataframe(
        filtered[
            ["Word", "Confidence (%)"]
        ],
        hide_index=True,
        use_container_width=True,
        height=350
    )

    st.caption(
        f"Showing {len(filtered)} of "
        f"{len(word_details)} recognised words."
    )

    st.download_button(
        "Download Word Confidence CSV",
        data=word_details.to_csv(
            index=False
        ).encode("utf-8"),
        file_name=(
            f"{Path(filename).stem}"
            "_word_confidence.csv"
        ),
        mime="text/csv",
        use_container_width=True,
        key="ocr_confidence_download"
    )

    st.info(
        "OCR confidence is Tesseract's estimated "
        "recognition confidence, not verified "
        "recognition accuracy."
    )


# =========================================================
# BEFORE AND AFTER COMPARISON
# =========================================================

def display_comparison(comparison, filename):

    st.subheader("Before and After OCR Comparison")

    if comparison is None:

        st.info(
            "Enable restoration before OCR "
            "when uploading a new document "
            "to compare the original and "
            "restored OCR outputs."
        )

        return

    original = comparison["original"]

    restored = comparison["restored"]

    c1, c2 = st.columns(2)

    with c1:

        st.markdown("**Original Document**")

        st.image(
            st.session_state.ocr_original_image,
            use_container_width=True
        )

    with c2:

        st.markdown("**Restored Document**")

        st.image(
            st.session_state.ocr_restored_image,
            use_container_width=True
        )

    report = create_ocr_comparison_report(
        comparison
    )

    st.dataframe(
        report,
        hide_index=True,
        use_container_width=True
    )

    confidence_change = comparison[
        "confidence_change"
    ]

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Word Count Change",
        f'{comparison["word_count_change"]:+d}',
        delta_color="off"
    )

    c2.metric(
        "Confidence Change",
        (
            f"{confidence_change:+.2f} pp"
            if confidence_change is not None
            else "N/A"
        ),
        delta_color="off"
    )

    c3.metric(
        "Character Change",
        f'{comparison["character_count_change"]:+d}',
        delta_color="off"
    )

    # -----------------------------------------------------
    # WORD COUNT CHART
    # -----------------------------------------------------

    chart_data = pd.DataFrame({
        "Image": ["Original", "Restored"],
        "Words": [
            original["word_count"],
            restored["word_count"]
        ],
        "Confidence": [
            original["average_confidence"],
            restored["average_confidence"]
        ]
    })

    c1, c2 = st.columns(2)

    with c1:

        st.markdown("**Word Count Comparison**")

        word_chart = alt.Chart(
            chart_data
        ).mark_bar(
            color="#60A5FA",
            cornerRadiusTopLeft=4,
            cornerRadiusTopRight=4
        ).encode(
            x=alt.X(
                "Image:N",
                sort=["Original", "Restored"],
                axis=alt.Axis(
                    title=None,
                    labelAngle=0
                )
            ),
            y=alt.Y(
                "Words:Q",
                scale=alt.Scale(zero=True)
            ),
            tooltip=[
                "Image:N",
                "Words:Q"
            ]
        ).properties(height=280)

        st.altair_chart(
            word_chart,
            use_container_width=True
        )

    with c2:

        st.markdown("**OCR Confidence Comparison**")

        if chart_data["Confidence"].notna().any():

            confidence_chart = alt.Chart(
                chart_data.dropna(
                    subset=["Confidence"]
                )
            ).mark_bar(
                color="#34D399",
                cornerRadiusTopLeft=4,
                cornerRadiusTopRight=4
            ).encode(
                x=alt.X(
                    "Image:N",
                    sort=["Original", "Restored"],
                    axis=alt.Axis(
                        title=None,
                        labelAngle=0
                    )
                ),
                y=alt.Y(
                    "Confidence:Q",
                    title="Confidence (%)",
                    scale=alt.Scale(
                        domain=[0, 100]
                    )
                ),
                tooltip=[
                    "Image:N",
                    alt.Tooltip(
                        "Confidence:Q",
                        format=".2f"
                    )
                ]
            ).properties(height=280)

            st.altair_chart(
                confidence_chart,
                use_container_width=True
            )

        else:

            st.info(
                "Confidence is unavailable."
            )

    # -----------------------------------------------------
    # TEXT COMPARISON
    # -----------------------------------------------------

    st.markdown("**Extracted Text Comparison**")

    c1, c2 = st.columns(2)

    with c1:

        st.text_area(
            "Original OCR Text",
            value=original["text"],
            height=350,
            disabled=True,
            key="ocr_original_comparison_text"
        )

    with c2:

        st.text_area(
            "Restored OCR Text",
            value=restored["text"],
            height=350,
            disabled=True,
            key="ocr_restored_comparison_text"
        )

    st.download_button(
        "Download OCR Comparison CSV",
        data=report.to_csv(
            index=False
        ).encode("utf-8"),
        file_name=(
            f"{Path(filename).stem}"
            "_ocr_comparison.csv"
        ),
        mime="text/csv",
        use_container_width=True,
        key="ocr_comparison_download"
    )

    st.info(
        "More extracted words or higher confidence "
        "does not necessarily indicate greater "
        "OCR accuracy. Reference text is required "
        "to calculate Character Error Rate (CER)."
    )


# =========================================================
# OCR SUMMARY REPORT
# =========================================================

def display_report(result, filename):

    st.subheader("OCR Summary Report")

    report = create_ocr_summary(result)

    report.insert(
        0,
        "Filename",
        filename
    )

    report.insert(
        1,
        "Restoration Method",
        st.session_state.ocr_applied_method
    )

    st.dataframe(
        report.T.rename(
            columns={0: "Value"}
        ).astype(str),
        use_container_width=True
    )

    st.download_button(
        "Download OCR Summary CSV",
        data=report.to_csv(
            index=False
        ).encode("utf-8"),
        file_name=(
            f"{Path(filename).stem}"
            "_ocr_summary.csv"
        ),
        mime="text/csv",
        use_container_width=True,
        key="ocr_summary_download"
    )


# =========================================================
# MAIN OCR PAGE
# =========================================================

def render():

    initialise_state()

    st.title("OCR Extraction")

    st.caption(
        "Convert document images into editable text "
        "using Tesseract OCR."
    )

    st.divider()

    # -----------------------------------------------------
    # CHECK TESSERACT
    # -----------------------------------------------------

    availability = check_ocr_availability()

    if not availability["available"]:

        st.error(
            "Tesseract OCR is unavailable."
        )

        st.code(availability["error"])

        return

    with st.expander("OCR Engine Information"):

        st.write(
            f'**Engine:** Tesseract '
            f'{availability["version"]}'
        )

        st.write(
            "**Installed languages:** "
            + ", ".join(
                availability["languages"]
            )
        )

        st.caption(
            availability["executable"]
        )

    # -----------------------------------------------------
    # DOCUMENT SOURCE
    # -----------------------------------------------------

    st.subheader("Document Source")

    source = st.radio(
        "Select document source",
        [
            "Upload a New Document",
            "Use Previously Restored Document"
        ],
        key="ocr_source"
    )

    image = None

    filename = ""

    applied_method = "None"

    if source == "Upload a New Document":

        uploaded_file = st.file_uploader(
            "Upload Document for OCR",
            type=["png", "jpg", "jpeg"],
            key="ocr_upload"
        )

        if uploaded_file is None:

            clear_results()

            st.session_state.ocr_signature = None

            st.info(
                "Upload a document image "
                "to begin text extraction."
            )

            return

        try:

            image = load_image(
                uploaded_file.getvalue()
            )

            filename = uploaded_file.name

        except Exception as error:

            clear_results()

            st.error(
                f"Unable to open document: {error}"
            )

            return

    else:

        saved = st.session_state.get(
            "restored_document"
        )

        if not saved or saved.get("image") is None:

            clear_results()

            st.session_state.ocr_signature = None

            st.warning(
                "No restored document is available. "
                "Open Restore Document or Batch "
                "Processing and select a document "
                "for OCR first."
            )

            return

        image = saved["image"]

        filename = saved.get(
            "filename",
            "restored_document.png"
        )

        applied_method = saved.get(
            "method",
            "Previously restored"
        )

        st.success(
            f"Imported document: {filename}"
        )

        st.caption(
            f"Restoration method: {applied_method}"
        )

    # -----------------------------------------------------
    # VALIDATE IMAGE
    # -----------------------------------------------------

    try:

        prepared = prepare_ocr_image(image)

        width, height = prepared.size

        if (
            width * height / 1_000_000
            > MAX_MEGAPIXELS
        ):

            clear_results()

            st.error(
                f"Image exceeds the "
                f"{MAX_MEGAPIXELS}-megapixel "
                "OCR processing limit."
            )

            return

        signature = (
            source,
            filename,
            applied_method,
            image_signature(image)
        )

    except Exception as error:

        clear_results()

        st.error(
            f"Unable to prepare document: {error}"
        )

        return

    if signature != st.session_state.ocr_signature:

        clear_results()

        st.session_state.ocr_signature = signature

    with st.expander(
        "Document Preview",
        expanded=True
    ):

        st.image(
            image,
            caption=filename,
            width=350
        )

        st.caption(
            f"Resolution: {width} x {height}"
        )

    # -----------------------------------------------------
    # OCR SETTINGS
    # -----------------------------------------------------

    st.divider()

    st.subheader("OCR Settings")

    languages = [
        language
        for language in availability["languages"]
        if language != "osd"
    ]

    if not languages:

        st.error(
            "No OCR recognition languages "
            "are installed."
        )

        return

    c1, c2 = st.columns(2)

    with c1:

        language = st.selectbox(
            "OCR Language",
            languages,
            index=(
                languages.index("eng")
                if "eng" in languages
                else 0
            ),
            format_func=lambda code: (
                LANGUAGE_NAMES.get(code, code)
            ),
            key="ocr_language"
        )

    with c2:

        layout = st.selectbox(
            "Page Layout",
            list(OCR_MODES.keys()),
            key="ocr_layout"
        )

    psm = OCR_MODES[layout]

    st.caption(
        "Automatic Page Layout is suitable "
        "for most document pages."
    )

    # -----------------------------------------------------
    # OPTIONAL RESTORATION
    # -----------------------------------------------------

    restore_first = False

    method = "Proposed SCARB"

    if source == "Upload a New Document":

        restore_first = st.checkbox(
            "Restore document before OCR",
            value=True,
            key="ocr_restore_first"
        )

        if restore_first:

            method = st.selectbox(
                "Restoration Method",
                METHODS,
                index=METHODS.index(
                    "Proposed SCARB"
                ),
                key="ocr_restoration_method"
            )

            st.info(
                "The document will be restored "
                "before text extraction. OCR will "
                "also be performed on the original "
                "image for comparison."
            )

    else:

        st.info(
            "The previously restored image will "
            "be used directly without applying "
            "restoration a second time."
        )

    settings = (
        language,
        psm,
        restore_first,
        method if restore_first else None
    )

    # -----------------------------------------------------
    # EXTRACT TEXT
    # -----------------------------------------------------

    if st.button(
        "Extract Text",
        type="primary",
        use_container_width=True,
        key="ocr_extract"
    ):

        clear_results()

        try:

            with st.spinner(
                "Extracting document text. "
                "Please wait..."
            ):

                if restore_first:

                    restoration = restore_document(
                        image,
                        method
                    )

                    corrected = restoration[
                        "corrected"
                    ]

                    comparison = compare_ocr(
                        image,
                        corrected,
                        language,
                        psm
                    )

                    result = comparison["restored"]

                    st.session_state.ocr_comparison = (
                        comparison
                    )

                    st.session_state.ocr_original_image = (
                        image
                    )

                    st.session_state.ocr_restored_image = (
                        corrected
                    )

                    applied_method = method

                else:

                    result = extract_text(
                        image,
                        language,
                        psm
                    )

                st.session_state.ocr_result = result

                st.session_state.ocr_filename = filename

                st.session_state.ocr_applied_method = (
                    applied_method
                )

                st.session_state.ocr_settings = settings

                st.session_state.ocr_editable_text = (
                    result["text"]
                )

            if result["has_text"]:

                st.success(
                    "Text extraction completed."
                )

            else:

                st.warning(
                    "OCR completed, but no readable "
                    "text was detected."
                )

        except Exception as error:

            clear_results()

            st.error(
                f"OCR extraction failed: {error}"
            )

            return

    # -----------------------------------------------------
    # DISPLAY SAVED RESULTS
    # -----------------------------------------------------

    result = st.session_state.ocr_result

    if result is None:

        return

    if settings != st.session_state.ocr_settings:

        st.warning(
            "OCR settings have changed. "
            "Click Extract Text again to apply "
            "the new settings."
        )

    st.divider()

    st.subheader("OCR Results")

    st.caption(
        f'Document: {st.session_state.ocr_filename} | '
        f'Method: {st.session_state.ocr_applied_method}'
    )

    display_metrics(result)

    tab1, tab2, tab3, tab4 = st.tabs([
        "Extracted Text",
        "Confidence Analysis",
        "Before and After",
        "OCR Report"
    ])

    with tab1:

        display_extracted_text(
            result,
            st.session_state.ocr_filename
        )

    with tab2:

        display_confidence(
            result,
            st.session_state.ocr_filename
        )

    with tab3:

        display_comparison(
            st.session_state.ocr_comparison,
            st.session_state.ocr_filename
        )

    with tab4:

        display_report(
            result,
            st.session_state.ocr_filename
        )
