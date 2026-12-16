import hashlib
import json

from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st

from docurestore.ai_service import (
    AI_TASKS,
    TRANSLATION_LANGUAGES,
    MAX_INPUT_CHARACTERS,
    check_ai_availability,
    generate_ai_response
)


# =========================================================
# TASK DESCRIPTIONS
# =========================================================

TASK_DESCRIPTIONS = {
    "Summarise Document": (
        "Generate a structured summary containing "
        "the main topic, important facts and key points."
    ),

    "Extract Key Information": (
        "Identify important names, dates, numbers, "
        "findings and recommendations."
    ),

    "Ask a Question": (
        "Ask a specific question about the supplied "
        "document text."
    ),

    "Correct OCR Text": (
        "Suggest corrections for spelling, spacing "
        "and punctuation errors caused by OCR."
    ),

    "Translate Document": (
        "Translate document text while preserving "
        "its original meaning and important details."
    )
}


# =========================================================
# SESSION STATE
# =========================================================

def initialise_ai_state():

    defaults = {
        "ai_result": None,
        "ai_result_metadata": None,
        "ai_input_signature": None,
        "ai_saved_widgets": {},
        "ai_saved_txt_file": None
    }

    for key, value in defaults.items():

        if key not in st.session_state:
            st.session_state[key] = value

    for key, value in (
        st.session_state.ai_saved_widgets.items()
    ):

        if key not in st.session_state:
            st.session_state[key] = value

    imported = st.session_state.get("ai_document")
    if isinstance(imported, dict) and imported.get("text", "").strip():
        incoming_signature = make_signature(imported)
        if st.session_state.get("ai_last_ocr_signature") != incoming_signature:
            st.session_state.ai_last_ocr_signature = incoming_signature
            st.session_state.ai_source_selector = "Import from OCR"
            st.session_state.ai_input_signature = None

            # Clear the previous question only for a new OCR document.
            st.session_state.ai_question_input = ""
            st.session_state.ai_saved_widgets.pop("ai_question_input", None)

            clear_ai_result()

    if "ai_input_text" not in st.session_state:
        st.session_state.ai_input_text = ""


def save_ai_workspace():

    widget_keys = [
        "ai_source_selector",
        "ai_input_text",
        "ai_task_selector",
        "ai_question_input",
        "ai_translation_language"
    ]

    saved = st.session_state.ai_saved_widgets.copy()

    for key in widget_keys:

        if key in st.session_state:
            saved[key] = st.session_state[key]

    st.session_state.ai_saved_widgets = saved


def clear_ai_result():

    st.session_state.ai_result = None
    st.session_state.ai_result_metadata = None


def make_signature(*values):

    content = json.dumps(
        values,
        ensure_ascii=False,
        default=str
    )

    return hashlib.sha256(
        content.encode("utf-8")
    ).hexdigest()


# =========================================================
# PAGE HEADER
# =========================================================

def show_ai_header():

    st.title("AI Assistant")

    st.caption(
        "Intelligent document understanding powered "
        "by Google Gemini."
    )

    st.info(
        "The AI Assistant is an optional document "
        "understanding feature. SCARB and all shadow "
        "removal methods remain based on classical "
        "image processing."
    )

    availability = check_ai_availability()

    col1, col2, col3 = st.columns(3)

    with col1:

        st.metric(
            "AI Provider",
            availability["provider"]
        )

    with col2:

        st.metric(
            "API Configuration",
            "Ready" if availability["available"]
            else "Not configured"
        )

    with col3:

        st.metric(
            "Available AI Tasks",
            len(AI_TASKS)
        )

    st.caption(
        f"Model: {availability['model']} | "
        "Internet connection required"
    )

    if not availability["available"]:

        st.warning(
            "Gemini API key is not configured. "
            "Please configure the project's .env file."
        )

    return availability


# =========================================================
# DOCUMENT INPUT
# =========================================================

def show_document_input():

    st.subheader("1. Document Input")

    imported_document = st.session_state.get(
        "ai_document"
    )

    has_ocr_document = (
        isinstance(imported_document, dict)
        and bool(
            imported_document.get("text", "").strip()
        )
    )

    sources = [
        "Import from OCR",
        "Enter text manually",
        "Upload TXT file"
    ]

    source = st.radio(
        "Document source",
        sources,
        index=0 if has_ocr_document else 1,
        key="ai_source_selector"
    )

    filename = "manual_document.txt"
    initial_text = ""

    if source == "Import from OCR":

        if has_ocr_document:

            filename = imported_document.get(
                "filename",
                "ocr_document.txt"
            )

            initial_text = imported_document["text"]

            st.success(
                f"Imported document: {filename}"
            )

            st.caption(
                "Text received from the OCR Extraction "
                "workspace. You can edit it below."
            )

        else:

            st.warning(
                "No OCR document has been imported. "
                "Open OCR Extraction, extract document "
                "text and click Send Text to AI Assistant."
            )

    elif source == "Upload TXT file":

        uploaded_file = st.file_uploader(
            "Upload a text document",
            type=["txt"],
            key="ai_txt_upload"
        )

        if uploaded_file is not None:

            filename = uploaded_file.name

            if uploaded_file.size > 1000000:

                st.session_state.ai_saved_txt_file = None

                st.error(
                    "The uploaded file exceeds the "
                    "1 MB file size limit."
                )

            else:

                try:

                    initial_text = (
                        uploaded_file.getvalue()
                        .decode("utf-8-sig")
                    )

                    st.session_state.ai_saved_txt_file = {
                        "filename": filename,
                        "text": initial_text
                    }

                    st.success(
                        f"Loaded: {filename}"
                    )

                except UnicodeDecodeError:

                    st.session_state.ai_saved_txt_file = None

                    st.error(
                        "Unable to read the file. "
                        "Please save it using UTF-8 encoding."
                    )

        elif st.session_state.ai_saved_txt_file:

            saved_file = (
                st.session_state.ai_saved_txt_file
            )

            filename = saved_file["filename"]

            initial_text = saved_file["text"]

            st.success(
                f"Previously uploaded document: {filename}"
            )

            if st.button(
                    "Remove Saved TXT Document",
                    key="ai_remove_saved_txt"
            ):
                st.session_state.ai_saved_txt_file = None

                st.session_state.ai_input_signature = None

                st.session_state.ai_saved_widgets.pop(
                    "ai_input_text", None
                )

                clear_ai_result()

                st.rerun()

    source_signature = make_signature(
        source, filename, initial_text
    )

    if (
        st.session_state.ai_input_signature
        != source_signature
    ):

        st.session_state.ai_input_text = initial_text

        st.session_state.ai_input_signature = (
            source_signature
        )

        clear_ai_result()

    document_text = st.text_area(
        "Document text",
        height=320,
        placeholder=(
            "Enter, paste or import document text here..."
        ),
        key="ai_input_text"
    )

    character_count = len(document_text)
    word_count = len(document_text.split())

    col1, col2 = st.columns(2)

    with col1:

        st.metric(
            "Characters",
            f"{character_count:,}"
        )

    with col2:

        st.metric(
            "Words",
            f"{word_count:,}"
        )

    st.caption(
        f"Maximum input: "
        f"{MAX_INPUT_CHARACTERS:,} characters."
    )

    if character_count > MAX_INPUT_CHARACTERS:

        st.error(
            "The document exceeds the character limit. "
            "Please divide it into smaller sections."
        )

    return document_text, filename, source


# =========================================================
# AI TASK CONFIGURATION
# =========================================================

def show_task_configuration():

    st.subheader("2. AI Task")

    task = st.selectbox(
        "Choose an AI task",
        AI_TASKS,
        key="ai_task_selector"
    )

    st.info(
        TASK_DESCRIPTIONS[task]
    )

    question = ""
    target_language = "Malay"

    if task == "Ask a Question":

        question = st.text_area(
            "Your question",
            placeholder=(
                "Example: What are the main findings "
                "of this document?"
            ),
            height=120,
            max_chars=2000,
            key="ai_question_input"
        )

        st.caption(
            "The answer should be based on the "
            "supplied document."
        )

    elif task == "Translate Document":

        target_language = st.selectbox(
            "Target language",
            TRANSLATION_LANGUAGES,
            index=TRANSLATION_LANGUAGES.index("Malay"),
            key="ai_translation_language"
        )

        st.caption(
            "Review translated technical terminology, "
            "names and numerical values."
        )

    elif task == "Correct OCR Text":

        st.warning(
            "AI corrections are suggestions only. "
            "Always compare the corrected text with "
            "the original document."
        )

    st.divider()

    st.markdown("#### Processing information")

    st.write("Provider: Google Gemini")
    st.write(f"Model: {check_ai_availability()['model']}")
    st.write("Processing: Cloud-based text generation")

    st.caption(
        "AI processing is separate from image restoration "
        "and does not change the original OCR results."
    )

    return task, question, target_language


# =========================================================
# PRIVACY AND CONSENT
# =========================================================

def show_privacy_notice(request_signature):

    st.subheader("3. Privacy and Consent")

    st.warning(
        "Your document text and any question you enter "
        "will be transmitted to Google's Gemini API. "
        "Do not submit confidential documents, passwords, "
        "identity numbers, medical records or private "
        "financial information."
    )

    st.caption(
        "Free-tier API usage may be subject to provider "
        "data-use policies and usage limits. Review "
        "Google's Gemini API terms before submitting text."
    )

    st.markdown(
        "[Google Gemini API Terms of Service]"
        "(https://ai.google.dev/gemini-api/terms)"
    )

    if (
        st.session_state.get("ai_consent_signature")
        != request_signature
    ):

        st.session_state["ai_consent"] = False

        st.session_state["ai_consent_signature"] = (
            request_signature
        )

    consent = st.checkbox(
        "I understand and consent to sending this "
        "document text and question to Google Gemini.",
        key="ai_consent"
    )

    return consent


# =========================================================
# PROCESS AI REQUEST
# =========================================================

def process_ai_request(
    document_text,
    filename,
    source,
    task,
    question,
    target_language,
    request_signature
):

    clear_ai_result()

    try:

        with st.spinner(
            "Gemini is analysing your document..."
        ):

            result = generate_ai_response(
                document_text=document_text,
                task=task,
                question=question,
                target_language=target_language
            )

        st.session_state.ai_result = result

        st.session_state.ai_result_metadata = {
            "filename": filename,
            "source": source,
            "task": task,
            "question": question,
            "target_language": (
                target_language
                if task == "Translate Document"
                else ""
            ),
            "timestamp": datetime.now().strftime(
                "%Y-%m-%d %H:%M:%S"
            ),
            "signature": request_signature
        }

    except ValueError as error:

        st.error(str(error))

    except Exception:

        st.error(
            "An unexpected error occurred while "
            "processing the AI request."
        )


# =========================================================
# AI RESPONSE EXPORT
# =========================================================

def show_response_downloads(result, metadata):

    st.markdown("#### Download Results")

    filename = metadata.get(
        "filename",
        "document.txt"
    )

    stem = Path(filename).stem

    task_slug = (
        metadata["task"]
        .lower()
        .replace(" ", "_")
    )

    response_text = result["response"]

    report_text = (
        "DOCURESTORE AI ASSISTANT REPORT\n"
        + "=" * 50
        + "\n\n"
        + f"Document: {filename}\n"
        + f"Source: {metadata['source']}\n"
        + f"Task: {metadata['task']}\n"
        + f"Provider: {result.get('provider')}\n"
        + f"Model: {result.get('model')}\n"
        + f"Generated: {metadata['timestamp']}\n"
        + f"Question: {metadata['question']}\n"
        + f"Target language: "
        + f"{metadata['target_language']}\n"
        + f"Processing time: "
        + f"{result['processing_time']:.4f} seconds\n"
        + f"Total tokens: "
        + f"{result.get('total_tokens')}\n"
        + f"Possibly truncated: "
        + f"{result.get('possibly_truncated')}\n\n"
        + "AI RESPONSE\n"
        + "-" * 50
        + "\n\n"
        + response_text
        + "\n\n"
        + "DISCLAIMER\n"
        + "AI-generated content may contain errors. "
        + "Verify important information against "
        + "the original document."
    )

    metrics = pd.DataFrame([{
        "Document": filename,
        "Source": metadata["source"],
        "Task": metadata["task"],
        "Provider": result.get("provider"),
        "Model": result.get("model"),
        "Processing Time (s)": round(
            result["processing_time"], 4
        ),
        "Input Characters": result.get(
            "input_characters"
        ),
        "Output Characters": result.get(
            "output_characters"
        ),
        "Input Tokens": result.get("input_tokens"),
        "Output Tokens": result.get("output_tokens"),
        "Total Tokens": result.get("total_tokens"),
        "Possibly Truncated": result.get(
            "possibly_truncated"
        ),
        "Generated": metadata["timestamp"]
    }])

    col1, col2, col3 = st.columns(3)

    with col1:

        st.download_button(
            "Download Response",
            data=response_text.encode("utf-8"),
            file_name=f"{stem}_{task_slug}.txt",
            mime="text/plain",
            use_container_width=True,
            key="ai_download_response"
        )

    with col2:

        st.download_button(
            "Download AI Report",
            data=report_text.encode("utf-8"),
            file_name=f"{stem}_ai_report.txt",
            mime="text/plain",
            use_container_width=True,
            key="ai_download_report"
        )

    with col3:

        st.download_button(
            "Download Metrics CSV",
            data=metrics.to_csv(
                index=False
            ).encode("utf-8-sig"),
            file_name=f"{stem}_ai_metrics.csv",
            mime="text/csv",
            use_container_width=True,
            key="ai_download_metrics"
        )


# =========================================================
# DISPLAY AI RESULTS
# =========================================================

def show_ai_results(request_signature):

    st.divider()

    st.subheader("4. AI Response")

    result = st.session_state.get("ai_result")

    metadata = st.session_state.get(
        "ai_result_metadata"
    )

    if result is None or metadata is None:

        st.info(
            "Your AI-generated response will appear "
            "here after processing."
        )

        return

    if metadata.get("signature") != request_signature:

        clear_ai_result()

        st.info(
            "The document or AI task has changed. "
            "Generate a new response to continue."
        )

        return

    if not result.get("success"):

        st.error(
            result.get(
                "error",
                "Unable to generate an AI response."
            )
        )

        return

    st.success(
        "AI response generated successfully."
    )

    if result.get("possibly_truncated"):

        st.warning(
            "The AI response may be incomplete because "
            "the output token limit was reached. "
            "Try processing a smaller document section."
        )

    col1, col2, col3, col4 = st.columns(4)

    with col1:

        st.metric(
            "Processing Time",
            f"{result['processing_time']:.2f} s"
        )

    with col2:

        st.metric(
            "Input Tokens",
            result.get("input_tokens")
            if result.get("input_tokens") is not None
            else "N/A"
        )

    with col3:

        st.metric(
            "Output Tokens",
            result.get("output_tokens")
            if result.get("output_tokens") is not None
            else "N/A"
        )

    with col4:

        st.metric(
            "Total Tokens",
            result.get("total_tokens")
            if result.get("total_tokens") is not None
            else "N/A"
        )

    response_tab, details_tab = st.tabs([
        "Generated Response",
        "Processing Details"
    ])

    with response_tab:

        st.markdown(
            f"#### {metadata['task']}"
        )

        with st.container(border=True):

            st.markdown(
                result["response"]
            )

        with st.expander("View plain response text"):

            st.code(
                result["response"],
                language=None
            )

        st.warning(
            "AI-generated information may contain errors. "
            "Verify important facts, corrections and "
            "translations before using them."
        )

    with details_tab:

        details = pd.DataFrame({
            "Property": [
                "Document",
                "Input source",
                "AI task",
                "Provider",
                "Model",
                "Input characters",
                "Output characters",
                "Finish reason",
                "Generated at"
            ],

            "Value": [
                metadata["filename"],
                metadata["source"],
                metadata["task"],
                result.get("provider", "N/A"),
                result.get("model", "N/A"),
                str(result.get("input_characters")),
                str(result.get("output_characters")),
                result.get("finish_reason", "N/A"),
                metadata["timestamp"]
            ]
        })

        st.dataframe(
            details,
            hide_index=True,
            use_container_width=True
        )

    show_response_downloads(
        result,
        metadata
    )

    if st.button(
        "Clear AI Response",
        key="ai_clear_response"
    ):

        clear_ai_result()

        st.rerun()


# =========================================================
# MAIN AI ASSISTANT PAGE
# =========================================================

def render():

    initialise_ai_state()

    availability = show_ai_header()

    st.divider()

    input_col, task_col = st.columns(
        [1.3, 1],
        gap="large"
    )

    with input_col:

        document_text, filename, source = (
            show_document_input()
        )

    with task_col:

        task, question, target_language = (
            show_task_configuration()
        )

    save_ai_workspace()

    request_signature = make_signature(
        document_text,
        filename,
        source,
        task,
        question,
        target_language
    )

    st.divider()

    consent = show_privacy_notice(
        request_signature
    )

    valid_text = (
        bool(document_text.strip())
        and len(document_text)
        <= MAX_INPUT_CHARACTERS
    )

    valid_question = (
        task != "Ask a Question"
        or bool(question.strip())
    )

    can_generate = (
        availability["available"]
        and valid_text
        and valid_question
        and consent
    )

    if not valid_text:

        st.caption(
            "Provide valid document text to continue."
        )

    elif not valid_question:

        st.caption(
            "Enter a question to continue."
        )

    elif not consent:

        st.caption(
            "Privacy consent is required before "
            "sending a request."
        )

    if st.button(
        "Generate AI Response",
        type="primary",
        use_container_width=True,
        disabled=not can_generate,
        key="ai_generate_response"
    ):

        process_ai_request(
            document_text=document_text,
            filename=filename,
            source=source,
            task=task,
            question=question,
            target_language=target_language,
            request_signature=request_signature
        )

    show_ai_results(
        request_signature
    )

    st.divider()

    st.caption(
        "DocuRestore AI Assistant | Google Gemini | "
        "Optional document understanding module"
    )


# =========================================================
# PAGE ENTRY POINTS
# =========================================================

def show():

    render()


def show_ai_page():

    render()
