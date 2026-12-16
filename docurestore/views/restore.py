
import hashlib
import pandas as pd
import numpy as np
import streamlit as st

from PIL import Image

from docurestore.config import METHODS
from docurestore.charts import display_metric_chart

from docurestore.processing import (
    load_image,
    analyse_document,
    restore_document,
    compare_methods,
    evaluate_restoration
)

from docurestore.recommendation import (
    recommend_method,
    PRIORITIES
)

from docurestore.export import (
    create_export_filename,
    export_image,
    export_pdf,
    export_csv,
    create_quality_report
)


# =========================================================
# SESSION STATE
# =========================================================

def initialise_state():

    defaults = {
        "restore_file_signature": None,
        "restore_analysis": None,
        "restore_result": None,
        "restore_comparison": None,
        "restored_document": None
    }

    for key, value in defaults.items():

        if key not in st.session_state:
            st.session_state[key] = value


# =========================================================
# FILE IDENTIFICATION
# =========================================================

def file_signature(uploaded_file):

    return hashlib.sha256(
        uploaded_file.getvalue()
    ).hexdigest()


# =========================================================
# MASK DISPLAY
# =========================================================

def mask_to_image(mask):

    mask = np.asarray(mask)

    mask = np.clip(mask, 0, 1)

    return Image.fromarray(
        (mask * 255).astype(np.uint8)
    )


# =========================================================
# DOCUMENT ANALYSIS
# =========================================================

def display_analysis(analysis):

    st.subheader("Document Analysis")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Resolution",
        analysis["resolution"]
    )

    c2.metric(
        "Mean Brightness",
        f'{analysis["mean_brightness"]:.1f}'
    )

    c3.metric(
        "Lighting Variation",
        f'{analysis["lighting_variation"]:.1f}'
    )

    c4.metric(
        "Graphics Coverage",
        f'{analysis["graphics_coverage"]:.2f}%'
    )

    with st.expander("Detailed document information"):

        details = {
            "Width": analysis["width"],
            "Height": analysis["height"],
            "Megapixels": analysis["megapixels"],
            "Contrast": analysis["contrast"],
            "Dark Pixel Percentage":
                analysis["dark_pixel_percentage"]
        }

        st.dataframe(
            pd.DataFrame(
                list(details.items()),
                columns=["Property", "Value"]
            ),
            hide_index=True,
            use_container_width=True
        )

        st.caption(
            "Lighting variation is an image-based "
            "indicator, not a direct measurement "
            "of physical shadow severity."
        )


# =========================================================
# RECOMMENDATION PANEL
# =========================================================

def display_recommendation(recommendation):

    st.subheader("Intelligent Recommendation")

    st.success(
        recommendation["recommended_method"]
    )

    st.write(recommendation["reason"])

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Lighting",
        recommendation["lighting_level"]
    )

    c2.metric(
        "Graphical Content",
        recommendation["graphics_level"]
    )

    c3.metric(
        "Brightness",
        recommendation["brightness_level"]
    )

    with st.expander("Recommendation explanation"):

        st.write(
            "**Basis:**",
            recommendation["recommendation_basis"]
        )

        st.write(
            "**Priority:**",
            recommendation["priority"]
        )

        for warning in recommendation.get(
            "warnings", []
        ):
            st.warning(warning)

        st.caption(
            recommendation["disclaimer"]
        )


# =========================================================
# DOWNLOAD PANEL
# =========================================================

def display_downloads(filename, result, quality):

    st.subheader("Download Restored Document")

    corrected = result["corrected"]
    method = result["method"]

    c1, c2, c3, c4 = st.columns(4)

    with c1:

        st.download_button(
            "Download PNG",
            data=export_image(corrected, "PNG"),
            file_name=create_export_filename(
                filename, method, "png"
            ),
            mime="image/png",
            use_container_width=True,
            key="restore_download_png"
        )

    with c2:

        st.download_button(
            "Download JPEG",
            data=export_image(corrected, "JPEG"),
            file_name=create_export_filename(
                filename, method, "jpg"
            ),
            mime="image/jpeg",
            use_container_width=True,
            key="restore_download_jpeg"
        )

    with c3:

        st.download_button(
            "Download PDF",
            data=export_pdf(corrected),
            file_name=create_export_filename(
                filename, method, "pdf"
            ),
            mime="application/pdf",
            use_container_width=True,
            key="restore_download_pdf"
        )

    with c4:

        report = create_quality_report(
            filename,
            result,
            quality
        )

        st.download_button(
            "Download CSV",
            data=export_csv(report),
            file_name=create_export_filename(
                filename, method, "csv"
            ),
            mime="text/csv",
            use_container_width=True,
            key="restore_download_csv"
        )


    st.caption(
        "PDF exports contain document images. "
        "They are not searchable PDFs."
    )

    # =====================================================
    # CONTINUE TO OCR EXTRACTION
    # =====================================================

    st.divider()

    st.subheader("Continue Processing")

    st.caption(
        "Extract readable text from the restored "
        "document without uploading it again."
    )

    def send_to_ocr():
        st.session_state["restored_document"] = {
            "filename": filename,
            "method": method,
            "image": corrected
        }

        st.session_state["ocr_source"] = (
            "Use Previously Restored Document"
        )

        st.session_state["navigation"] = (
            "OCR Extraction"
        )

    st.button(
        "Send to OCR Extraction",
        type="primary",
        use_container_width=True,
        key="restore_send_to_ocr",
        on_click=send_to_ocr
    )

    st.caption(
        "The restored document will be transferred "
        "directly to the OCR Extraction workspace."
    )



# =========================================================
# RESTORATION RESULTS
# =========================================================

def display_results(
    image,
    result,
    analysis,
    filename,
    quality
):

    st.subheader("Restoration Results")

    st.caption(
        f'Applied method: {result["method"]}'
    )

    c1, c2 = st.columns(2)

    with c1:

        st.markdown("**Original Document**")

        st.image(
            image,
            use_container_width=True
        )

    with c2:

        st.markdown("**Restored Document**")

        st.image(
            result["corrected"],
            use_container_width=True
        )

    c1, c2 = st.columns(2)

    c1.metric(
        "Processing Time",
        f'{result["processing_time"]:.3f} s'
    )

    c2.metric(
        "Resolution",
        result["resolution"]
    )

    if quality is not None:

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Restored RMSE",
            f'{quality["corrected_rmse"]:.2f}'
        )

        c2.metric(
            "Restored SSIM",
            f'{quality["corrected_ssim"]:.4f}'
        )

        improvement = quality["rmse_improvement"]

        c3.metric(
            "RMSE Reduction",
            (
                f"{improvement:.2f}%"
                if improvement is not None
                else "N/A"
            )
        )

    with st.expander("Advanced restoration details"):
        st.metric("Soft Mask Coverage", f'{result["graphics_coverage"]:.2f}%')
        if result["method"] == "Proposed SCARB":

            show_mask = st.checkbox(
                "Show graphical protection mask",
                value=False,
                key="restore_show_mask"
            )

            if show_mask:

                st.subheader(
                    "Graphical Protection Mask"
                )

                mask = analysis["graphics_mask"]

                c1, c2 = st.columns(2)

                with c1:

                    st.image(
                        image,
                        caption="Original document",
                        use_container_width=True
                    )

                with c2:

                    st.image(
                        mask_to_image(mask),
                        caption="Detected protection regions",
                        use_container_width=True
                    )

                st.info(
                    "Brighter mask regions receive more "
                    "protection from rolling-ball correction. "
                    "Detected regions may include graphics, "
                    "text, table lines or shadow boundaries."
                )

    st.caption(
        "Restoration output is grayscale. "
        "Original colour information is not preserved."
    )

    st.divider()

    display_downloads(
        filename,
        result,
        quality
    )


# =========================================================
# METHOD COMPARISON
# =========================================================

def display_comparison(comparison, reference):

    st.subheader("Restoration Method Comparison")

    if not comparison:

        st.info(
            "Enable Compare All Methods before "
            "restoring the document to view this section."
        )

        return

    columns = st.columns(2)

    for index, (method, result) in enumerate(
        comparison.items()
    ):

        with columns[index % 2]:

            st.markdown(f"**{method}**")

            st.image(
                result["corrected"],
                use_container_width=True
            )

            st.caption(
                f'Processing time: '
                f'{result["processing_time"]:.3f} seconds'
            )

    rows = []

    for method, result in comparison.items():

        row = {
            "Method": method,
            "Processing Time (s)": round(
                result["processing_time"], 4
            )
        }

        if reference is not None:

            quality = evaluate_restoration(
                result,
                reference
            )

            row["RMSE"] = round(
                quality["corrected_rmse"], 4
            )

            row["SSIM"] = round(
                quality["corrected_ssim"], 6
            )

        rows.append(row)

    dataframe = pd.DataFrame(rows)

    st.dataframe(
        dataframe,
        hide_index=True,
        use_container_width=True
    )

    if reference is not None:

        best_rmse = dataframe.loc[
            dataframe["RMSE"].idxmin()
        ]

        best_ssim = dataframe.loc[
            dataframe["SSIM"].idxmax()
        ]

        c1, c2 = st.columns(2)

        with c1:

            st.success(
                f'Lowest RMSE: {best_rmse["Method"]} '
                f'({best_rmse["RMSE"]:.4f})'
            )

        with c2:

            st.success(
                f'Highest SSIM: {best_ssim["Method"]} '
                f'({best_ssim["SSIM"]:.6f})'
            )

        c1, c2 = st.columns(2)

        with c1:

            st.markdown("**RMSE Comparison**")

            display_metric_chart(
                dataframe,
                category="Method",
                metric="RMSE",
                color="#60A5FA"
            )

            st.caption("Lower is better.")

        with c2:

            st.markdown("**SSIM Comparison**")

            display_metric_chart(
                dataframe,
                category="Method",
                metric="SSIM",
                color="#34D399"
            )

            st.caption("Higher is better.")



    st.download_button(
        "Download Comparison CSV",
        data=export_csv(dataframe),
        file_name="method_comparison.csv",
        mime="text/csv",
        key="restore_comparison_download"
    )


# =========================================================
# QUALITY EVALUATION
# =========================================================

def display_quality(reference, quality):

    st.subheader("Quality Evaluation")

    if reference is None or quality is None:

        st.info(
            "Ground truth is optional for restoration, "
            "but required for RMSE and SSIM evaluation."
        )

        return

    st.image(
        reference,
        caption="Ground truth reference",
        width=350
    )

    dataframe = pd.DataFrame([
        {
            "Image": "Original",
            "RMSE": quality["original_rmse"],
            "SSIM": quality["original_ssim"]
        },
        {
            "Image": "Restored",
            "RMSE": quality["corrected_rmse"],
            "SSIM": quality["corrected_ssim"]
        }
    ])

    st.dataframe(
        dataframe.round(6),
        hide_index=True,
        use_container_width=True
    )

    c1, c2 = st.columns(2)

    with c1:

        st.markdown("**RMSE — Lower is Better**")

        display_metric_chart(
            dataframe,
            category="Image",
            metric="RMSE",
            color="#60A5FA"
        )

    with c2:

        st.markdown("**SSIM — Higher is Better**")

        display_metric_chart(
            dataframe,
            category="Image",
            metric="SSIM",
            color="#34D399"
        )

    improvement = quality["rmse_improvement"]

    if improvement is None:

        st.info(
            "Relative RMSE reduction is undefined "
            "because the original RMSE is zero."
        )

    elif improvement > 0:

        st.success(
            f"RMSE reduced by {improvement:.2f}% "
            "compared with the original image."
        )

    elif improvement < 0:

        st.warning(
            f"RMSE increased by "
            f"{abs(improvement):.2f}%. "
            "Consider another restoration method."
        )

    else:

        st.info("RMSE remained unchanged.")

    if quality["ssim_improvement"] < 0:

        st.warning(
            "SSIM decreased after restoration."
        )

    st.caption(
        "RMSE measures pixel intensity error. "
        "SSIM measures structural similarity. "
        "Both require a correctly aligned reference "
        "and are not direct measures of OCR accuracy."
    )


# =========================================================
# MAIN RESTORE PAGE
# =========================================================

def render():

    initialise_state()

    st.title("Restore Document")

    st.caption(
        "Remove unwanted shadows, analyse document "
        "content and compare restoration methods."
    )

    st.divider()

    # -----------------------------------------------------
    # Upload
    # -----------------------------------------------------

    uploaded_file = st.file_uploader(
        "Upload Document", type=["png", "jpg", "jpeg"],
        key="restore_upload"
    )
    advanced = st.checkbox("Enable advanced quality evaluation", value=False,
                           key="restore_advanced")
    reference_file = None
    if advanced:
        with st.expander("Reference image (optional)", expanded=True):
            st.caption("Only needed for research metrics. Use an aligned, shadow-free image.")
            reference_file = st.file_uploader(
                "Upload Ground Truth", type=["png", "jpg", "jpeg"],
                key="restore_reference"
            )

    if uploaded_file is None:

        st.info(
            "Upload a document image to begin."
        )

        return

    # -----------------------------------------------------
    # Load document
    # -----------------------------------------------------

    try:

        uploaded_file.seek(0)

        image = load_image(uploaded_file)

    except Exception as error:

        st.error(
            f"Unable to load document: {error}"
        )

        return

    signature = file_signature(uploaded_file)

    if (
        signature
        != st.session_state.restore_file_signature
    ):

        st.session_state.restore_file_signature = (
            signature
        )

        st.session_state.restore_analysis = None
        st.session_state.restore_result = None
        st.session_state.restore_comparison = None
        st.session_state.restored_document = None

    # -----------------------------------------------------
    # Optional reference
    # -----------------------------------------------------

    reference = None

    if reference_file is not None:

        try:

            reference_file.seek(0)

            reference = load_image(reference_file)

            if reference.size != image.size:

                st.error(
                    "Ground truth dimensions must "
                    "match the uploaded document."
                )

                return

        except Exception as error:

            st.error(
                f"Unable to load ground truth: {error}"
            )

            return

        st.caption(
            "Matching dimensions do not guarantee "
            "alignment. Use a registered reference "
            "for meaningful quality measurements."
        )

    # -----------------------------------------------------
    # Analyse document
    # -----------------------------------------------------

    if st.session_state.restore_analysis is None:

        try:

            with st.spinner(
                "Analysing document content..."
            ):

                st.session_state.restore_analysis = (
                    analyse_document(image)
                )

        except Exception as error:

            st.error(
                f"Document analysis failed: {error}"
            )

            return

    analysis = st.session_state.restore_analysis

    with st.expander("Advanced document analysis"):
        display_analysis(analysis)

    st.divider()

    # -----------------------------------------------------
    # Recommendation
    # -----------------------------------------------------

    priority = st.selectbox(
        "Restoration Priority",
        PRIORITIES,
        key="restore_priority"
    )

    recommendation = recommend_method(
        analysis,
        priority
    )

    display_recommendation(recommendation)

    st.divider()

    # -----------------------------------------------------
    # Restoration settings
    # -----------------------------------------------------

    st.subheader("Restoration Settings")

    use_recommended = st.checkbox(
        "Use recommended method",
        value=True,
        key="restore_use_recommended"
    )

    if use_recommended:

        selected_method = recommendation[
            "recommended_method"
        ]

        st.info(
            f"Selected method: {selected_method}"
        )

    else:

        selected_method = st.selectbox(
            "Select Restoration Method",
            METHODS,
            key="restore_manual_method"
        )

    compare_all = st.checkbox(
        "Compare All Methods",
        value=False,
        key="restore_compare_all"
    )

    with st.expander("Algorithm Parameters"):

        st.write("Uniform brightness factor: 1.10")
        st.write("Rolling-ball radius: 10 pixels")
        st.write("Morphological kernel: 11")
        st.write("SCARB minimum thickness: 30 pixels")
        st.write("SCARB protection strength: 0.50")

        st.caption(
            "Parameters are fixed to match the "
            "project's experimental configuration."
        )

    # -----------------------------------------------------
    # Run restoration
    # -----------------------------------------------------

    if st.button(
        "Restore Document",
        type="primary",
        use_container_width=True,
        key="restore_run"
    ):

        st.session_state.restore_result = None
        st.session_state.restore_comparison = None
        st.session_state.restored_document = None

        try:

            with st.spinner(
                "Restoring document. Please wait..."
            ):

                if compare_all:

                    comparison = compare_methods(image)

                    result = comparison[selected_method]

                else:

                    comparison = None

                    result = restore_document(
                        image,
                        selected_method
                    )

                st.session_state.restore_result = result

                st.session_state.restore_comparison = (
                    comparison
                )

                st.session_state.restored_document = {
                    "filename": uploaded_file.name,
                    "method": result["method"],
                    "image": result["corrected"]
                }

            st.success(
                "Document restoration completed."
            )

        except Exception as error:

            st.error(
                f"Restoration failed: {error}"
            )

            return

    # -----------------------------------------------------
    # Display stored results
    # -----------------------------------------------------

    result = st.session_state.restore_result

    if result is None:

        return

    if result["method"] != selected_method:

        st.warning(
            "The selected method has changed. "
            "Click Restore Document to apply "
            "the new selection."
        )

    comparison = st.session_state.restore_comparison

    if compare_all != (comparison is not None):

        st.info(
            "Comparison settings have changed. "
            "Run restoration again to apply them."
        )

    quality = None

    if reference is not None:

        try:

            quality = evaluate_restoration(
                result,
                reference
            )

        except Exception as error:

            st.error(
                f"Quality evaluation failed: {error}"
            )

    st.divider()

    display_results(image, result, analysis, uploaded_file.name, quality)

    if comparison is not None:
        with st.expander("Method Comparison"):
            display_comparison(comparison, reference)

    if advanced:
        with st.expander("Quality Evaluation", expanded=quality is not None):
            display_quality(reference, quality)


# Alternative page entry points

def render_restore():
    render()


def show():
    render()


def show_restore():
    render()


def render_restore_page():
    render()
