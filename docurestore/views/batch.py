
import time
import hashlib
from io import BytesIO
from pathlib import Path

import pandas as pd
import streamlit as st

from docurestore.config import METHODS
from docurestore.image_output import (
    load_full_resolution, tuned_output, image_bytes, as_pil
)

from docurestore.processing import (
    analyse_document,
    restore_document
)

from docurestore.recommendation import (
    recommend_method,
    PRIORITIES
)

from docurestore.export import (
    create_export_filename,
    export_csv,
    export_zip
)


# =========================================================
# BATCH PROCESSING LIMITS
# =========================================================

MAX_DOCUMENTS = 20
MAX_MEGAPIXELS = 5


# =========================================================
# SESSION STATE
# =========================================================

def initialise_state():

    defaults = {
        "batch_signature": None,
        "batch_results": None,
        "batch_elapsed_time": 0.0,
        "batch_settings": None
    }

    for key, value in defaults.items():

        if key not in st.session_state:

            st.session_state[key] = value


# =========================================================
# IDENTIFY UPLOADED FILES
# =========================================================

def create_batch_signature(uploaded_files):

    return tuple(
        (
            file.name,
            hashlib.sha256(
                file.getvalue()
            ).hexdigest()
        )
        for file in uploaded_files
    )


# =========================================================
# PROCESS INDIVIDUAL DOCUMENT
# =========================================================

def process_document(
    uploaded_file,
    strategy,
    priority,
    manual_method,
    index,
    output_colour="Preserve Original Colours",
    strength=35
):

    start_time = time.perf_counter()

    try:

        image = load_full_resolution(BytesIO(uploaded_file.getvalue()))

        width, height = image.size

        megapixels = (
            width * height
        ) / 1_000_000

        if megapixels > MAX_MEGAPIXELS:

            raise ValueError(
                f"Image exceeds the "
                f"{MAX_MEGAPIXELS}-megapixel "
                "batch processing limit."
            )

        recommendation = None

        if strategy == "Automatic Recommendation":

            analysis = analyse_document(image)

            recommendation = recommend_method(
                analysis,
                priority
            )

            method = recommendation[
                "recommended_method"
            ]

            reason = recommendation["reason"]

        else:

            method = manual_method

            reason = (
                "Method selected manually "
                "for the entire batch."
            )

        result = restore_document(
            image,
            method
        )

        corrected = tuned_output(
            image, result["corrected"], strength,
            colour=output_colour == "Preserve Original Colours"
        )
        elapsed_time = (
            time.perf_counter() - start_time
        )

        return {
            "index": index,
            "filename": uploaded_file.name,
            "status": "Success",
            "method": method,
            "reason": reason,
            "original": image,
            "corrected": corrected,
            "output_colour": output_colour,
            "strength": strength,
            "width": result["width"],
            "height": result["height"],
            "resolution": result["resolution"],
            "graphics_coverage":
                result["graphics_coverage"],
            "processing_time":
                result["processing_time"],
            "total_time": elapsed_time,
            "error": ""
        }

    except Exception as error:

        return {
            "index": index,
            "filename": uploaded_file.name,
            "status": "Failed",
            "method": "",
            "reason": "",
            "original": None,
            "corrected": None,
            "output_colour": output_colour,
            "strength": strength,
            "width": None,
            "height": None,
            "resolution": "",
            "graphics_coverage": None,
            "processing_time": None,
            "total_time": (
                time.perf_counter() - start_time
            ),
            "error": str(error)
        }


# =========================================================
# PROCESS ENTIRE BATCH
# =========================================================

def process_batch(
    uploaded_files,
    strategy,
    priority,
    manual_method,
    output_colour="Preserve Original Colours",
    strength=35
):

    results = []

    total = len(uploaded_files)

    progress = st.progress(
        0.0,
        text="Preparing documents..."
    )

    status = st.empty()

    batch_start = time.perf_counter()

    for index, uploaded_file in enumerate(
        uploaded_files,
        start=1
    ):

        status.info(
            f"Processing {index} of {total}: "
            f"{uploaded_file.name}"
        )

        result = process_document(
            uploaded_file,
            strategy,
            priority,
            manual_method,
            index,
            output_colour,
            strength
        )

        results.append(result)

        progress.progress(
            index / total,
            text=(
                f"Processed {index} "
                f"of {total} documents"
            )
        )

    elapsed_time = (
        time.perf_counter() - batch_start
    )

    status.empty()

    progress.progress(
        1.0,
        text="Batch processing completed."
    )

    return results, elapsed_time


# =========================================================
# BATCH REPORT
# =========================================================

def create_batch_report(results):

    rows = []

    for result in results:

        processing_time = result[
            "processing_time"
        ]

        coverage = result[
            "graphics_coverage"
        ]

        rows.append({
            "Document Number": result["index"],
            "Filename": result["filename"],
            "Status": result["status"],
            "Restoration Method": result["method"],
            "Output Colour": result.get("output_colour", "Grayscale"),
            "Restoration Strength (%)": result.get("strength", 100),
            "Resolution": result["resolution"],
            "Base Processing Time (s)": (
                round(processing_time, 4)
                if processing_time is not None
                else None
            ),
            "Total Document Time (s)": round(
                result["total_time"], 4
            ),
            "Soft Mask Coverage (%)": (
                round(coverage, 4)
                if coverage is not None
                else None
            ),
            "Recommendation Reason":
                result["reason"],
            "Error": result["error"]
        })

    return pd.DataFrame(rows)


# =========================================================
# BATCH SUMMARY
# =========================================================

def display_summary(results, elapsed_time):

    successful = [
        result for result in results
        if result["status"] == "Success"
    ]

    failed = [
        result for result in results
        if result["status"] == "Failed"
    ]

    st.subheader("Batch Processing Summary")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Total Documents",
        len(results)
    )

    c2.metric(
        "Successful",
        len(successful)
    )

    c3.metric(
        "Failed",
        len(failed)
    )

    c4.metric(
        "Total Time",
        f"{elapsed_time:.2f} s"
    )

    if successful and not failed:

        st.success(
            "All documents were restored successfully."
        )

    elif successful and failed:

        st.warning(
            f"{len(successful)} documents restored. "
            f"{len(failed)} documents failed."
        )

    else:

        st.error(
            "No documents were restored successfully."
        )

    if successful:

        average_time = sum(
            result["processing_time"]
            for result in successful
        ) / len(successful)

        st.caption(
            f"Average algorithm processing time: "
            f"{average_time:.3f} seconds per "
            "successful document."
        )

    return successful, failed


# =========================================================
# INDIVIDUAL DOCUMENT PREVIEW
# =========================================================

def display_preview(successful):

    st.subheader("Document Preview")

    if not successful:

        st.info(
            "No successfully restored documents "
            "are available for preview."
        )

        return

    options = {
        (
            f'{result["index"]:02d} - '
            f'{result["filename"]}'
        ): result
        for result in successful
    }

    selected = st.selectbox(
        "Select a restored document",
        list(options.keys()),
        key="batch_preview_selection"
    )

    result = options[selected]

    st.caption(
        f'Applied method: {result["method"]} · '
        f'{result.get("strength", 100)}% strength · '
        f'{result.get("output_colour", "Grayscale")}'
    )

    c1, c2 = st.columns(2)

    with c1:

        st.markdown("**Original Document**")

        st.image(
            result["original"],
            use_container_width=True, output_format="PNG"
        )

    with c2:

        st.markdown("**Restored Document**")

        st.image(
            result["corrected"],
            use_container_width=True, output_format="PNG"
        )

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Base Processing Time",
        f'{result["processing_time"]:.3f} s'
    )

    c2.metric(
        "Resolution",
        result["resolution"]
    )

    c3.metric(
        "Soft Mask Coverage",
        f'{result["graphics_coverage"]:.2f}%'
    )

    with st.expander("Method selection explanation"):

        st.write(result["reason"])

    st.download_button(
        "Download Selected Document",
        data=image_bytes(result["corrected"], "PNG"),
        file_name=batch_output_filename(result),
        mime="image/png",
        key="batch_single_download"
    )


    st.divider()

    st.subheader("Continue Processing")

    st.caption(
        "Extract text from the selected restored "
        "document without uploading it again."
    )

    def send_batch_document_to_ocr():

        st.session_state["restored_document"] = {
            "filename": result["filename"],
            "method": (
                f'{result["method"]} · {result.get("strength", 100)}% · '
                f'{result.get("output_colour", "Grayscale")}'
            ),
            "image": result["corrected"]
        }

        st.session_state["ocr_source"] = (
            "Use Previously Restored Document"
        )

        st.session_state["navigation"] = (
            "OCR Extraction"
        )

    st.button(
        "Use This Document for OCR",
        type="primary",
        use_container_width=True,
        key="batch_send_to_ocr",
        on_click=send_batch_document_to_ocr
    )



# =========================================================
# PROCESSING REPORT
# =========================================================

def display_report(results):

    st.subheader("Batch Processing Report")

    dataframe = create_batch_report(results)

    st.dataframe(
        dataframe,
        hide_index=True,
        use_container_width=True
    )

    successful = dataframe[
        dataframe["Status"] == "Success"
    ]

    if not successful.empty:

        method_counts = (
            successful["Restoration Method"]
            .value_counts()
            .rename_axis("Method")
            .reset_index(name="Documents")
        )

        st.markdown("**Methods Used**")

        st.dataframe(
            method_counts,
            hide_index=True,
            use_container_width=True
        )

    failed = dataframe[
        dataframe["Status"] == "Failed"
    ]

    if not failed.empty:

        st.markdown("**Failed Documents**")

        st.dataframe(
            failed[["Filename", "Error"]],
            hide_index=True,
            use_container_width=True
        )

    st.caption(
        "Batch processing does not require "
        "ground truth images. RMSE and SSIM "
        "are therefore not calculated here. Base processing time "
        "and soft mask coverage describe the underlying method; "
        "total document time includes output adjustment."
    )

    return dataframe


# =========================================================
# BATCH DOWNLOADS
# =========================================================

def batch_output_filename(result):
    base = create_export_filename(result["filename"], result["method"], "png")
    mode = "colour" if result.get("output_colour") == "Preserve Original Colours" else "grayscale"
    return f'{Path(base).stem}_{result.get("strength", 100)}pct_{mode}.png'


def colour_batch_pdf(images):
    """Preserve the displayed output in each PDF page."""
    pages = [as_pil(image).convert("RGB") for image in images]
    if not pages:
        raise ValueError("No restored images to export.")
    buffer = BytesIO()
    pages[0].save(buffer, format="PDF", save_all=True,
                  append_images=pages[1:], resolution=150, quality=95,
                  subsampling=0)
    return buffer.getvalue()


def display_downloads(results, successful):

    st.subheader("Batch Downloads")

    dataframe = create_batch_report(results)

    csv_data = export_csv(dataframe)

    st.download_button(
        "Download Batch CSV Report",
        data=csv_data,
        file_name="docurestore_batch_report.csv",
        mime="text/csv",
        use_container_width=True,
        key="batch_csv_download"
    )

    if not successful:

        st.info(
            "Image and PDF downloads require "
            "at least one successful restoration."
        )

        return

    if st.button(
        "Prepare ZIP and PDF Downloads",
        use_container_width=True,
        key="batch_prepare_downloads"
    ):

        try:

            with st.spinner(
                "Preparing downloadable files..."
            ):

                zip_files = []

                for result in successful:

                    filename = batch_output_filename(result)

                    filename = (
                        f'{result["index"]:02d}_'
                        f'{filename}'
                    )

                    image_data = image_bytes(result["corrected"], "PNG")

                    zip_files.append(
                        (filename, image_data)
                    )

                zip_files.append(
                    (
                        "batch_report.csv",
                        csv_data
                    )
                )

                zip_data = export_zip(zip_files)

                pdf_data = colour_batch_pdf([
                    result["corrected"] for result in successful
                ])

                st.session_state.batch_downloads = {
                    "zip": zip_data,
                    "pdf": pdf_data
                }

            st.success(
                "Download files are ready."
            )

        except Exception as error:

            st.error(
                f"Unable to prepare downloads: {error}"
            )

    downloads = st.session_state.get(
        "batch_downloads"
    )

    if downloads:

        c1, c2 = st.columns(2)

        with c1:

            st.download_button(
                "Download ZIP Archive",
                data=downloads["zip"],
                file_name=(
                    "docurestore_restored_documents.zip"
                ),
                mime="application/zip",
                use_container_width=True,
                key="batch_zip_download"
            )

        with c2:

            st.download_button(
                "Download Combined PDF",
                data=downloads["pdf"],
                file_name=(
                    "docurestore_combined_documents.pdf"
                ),
                mime="application/pdf",
                use_container_width=True,
                key="batch_pdf_download"
            )

    st.caption(
        "ZIP contains all successful restored images "
        "and the batch report. The combined PDF "
        "contains one page per successful document, "
        "in processing order."
    )


# =========================================================
# MAIN BATCH PROCESSING PAGE
# =========================================================

def render():

    initialise_state()

    st.title("Batch Processing")

    st.caption(
        "Restore multiple documents using "
        "classical image processing methods."
    )

    st.divider()

    uploaded_files = st.file_uploader(
        "Upload Multiple Documents",
        type=["png", "jpg", "jpeg"],
        accept_multiple_files=True,
        key="batch_upload"
    )

    st.caption(
        f"Maximum {MAX_DOCUMENTS} documents per batch. "
        f"Maximum {MAX_MEGAPIXELS} megapixels per image."
    )

    if not uploaded_files:

        st.session_state.batch_signature = None
        st.session_state.batch_results = None
        st.session_state.batch_downloads = None

        st.info(
            "Upload multiple document images "
            "to begin batch processing."
        )

        return

    if len(uploaded_files) > MAX_DOCUMENTS:

        st.error(
            f"Please upload no more than "
            f"{MAX_DOCUMENTS} documents."
        )

        return

    signature = create_batch_signature(
        uploaded_files
    )

    if (
        signature
        != st.session_state.batch_signature
    ):

        st.session_state.batch_signature = (
            signature
        )

        st.session_state.batch_results = None
        st.session_state.batch_downloads = None

        st.session_state.pop(
            "batch_preview_selection",
            None
        )

    st.success(
        f"{len(uploaded_files)} document(s) "
        "ready for processing."
    )

    with st.expander("Uploaded Documents"):

        upload_table = pd.DataFrame([
            {
                "Document": index,
                "Filename": file.name,
                "File Size (MB)": round(
                    file.size / (1024 * 1024),
                    2
                )
            }
            for index, file in enumerate(
                uploaded_files,
                start=1
            )
        ])

        st.dataframe(
            upload_table,
            hide_index=True,
            use_container_width=True
        )

    st.divider()

    st.subheader("Batch Restoration Settings")

    strategy = st.radio(
        "Processing Strategy",
        [
            "Automatic Recommendation",
            "Apply Same Method to All Documents"
        ],
        key="batch_strategy"
    )

    priority = "Automatic Recommendation"

    manual_method = "Proposed SCARB"

    if strategy == "Automatic Recommendation":

        priority = st.selectbox(
            "Restoration Priority",
            PRIORITIES,
            key="batch_priority"
        )

        st.info(
            "Each document will be analysed "
            "individually before selecting "
            "a restoration method."
        )

    else:

        manual_method = st.selectbox(
            "Restoration Method",
            METHODS,
            key="batch_manual_method"
        )

        st.info(
            f"All documents will use "
            f"{manual_method}."
        )

    output_colour = st.radio(
        "Output colour",
        ["Preserve Original Colours", "Grayscale"],
        horizontal=True, key="batch_output_colour"
    )
    strength = st.slider(
        "Restoration Strength", 0, 100, value=35, step=5,
        key="batch_strength",
        help="0% keeps the source; 100% applies the full selected correction."
    )
    settings = (strategy, priority, manual_method, output_colour, strength)

    st.caption(
        "The same strength and colour settings apply to every document. "
        "Documents are processed sequentially. "
        "Use Restore Document for individual cropping, rotation or Gentle Lighting."
    )

    if st.button(
        "Start Batch Restoration",
        type="primary",
        use_container_width=True,
        key="batch_start"
    ):

        st.session_state.batch_results = None
        st.session_state.batch_downloads = None

        st.session_state.pop(
            "batch_preview_selection",
            None
        )

        results, elapsed_time = process_batch(
            uploaded_files,
            strategy,
            priority,
            manual_method,
            output_colour,
            strength
        )

        st.session_state.batch_results = results

        st.session_state.batch_elapsed_time = (
            elapsed_time
        )

        st.session_state.batch_settings = settings

    results = st.session_state.batch_results

    if results is None:

        return

    if (
        settings
        != st.session_state.batch_settings
    ):

        st.warning(
            "Processing settings have changed. "
            "Start batch restoration again "
            "to apply the new settings."
        )

    st.divider()

    successful, failed = display_summary(
        results,
        st.session_state.batch_elapsed_time
    )

    tab1, tab2, tab3 = st.tabs([
        "Document Preview",
        "Processing Report",
        "Batch Downloads"
    ])

    with tab1:

        display_preview(successful)

    with tab2:

        display_report(results)

    with tab3:

        display_downloads(
            results,
            successful
        )
