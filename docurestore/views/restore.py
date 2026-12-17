
import hashlib
from pathlib import Path
import pandas as pd
import numpy as np
import streamlit as st

from PIL import Image
from streamlit_cropper import st_cropper
from docurestore.crop import (
    detect_document_corners, perspective_crop
)
from docurestore.corner_editor import edit_corners
from docurestore.image_output import (
    load_full_resolution, rotate_quarter_turns, sharpen_crop,
    preserve_colours, image_bytes, tuned_output
)

from docurestore.config import METHODS
from docurestore.charts import display_metric_chart

from docurestore.processing import (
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
        "restore_crop_source": None,
        "restore_rotation": 0,
        "restore_crop_box": None,
        "restore_crop_revision": 0,
        "restore_auto_candidate": None,
        "restore_auto_edited": None,
        "restore_corner_revision": 0,
        "restore_auto_applied": None,
        "restore_auto_failed": False,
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

def display_downloads(filename, result, quality, colour_output=None, output_label=None, output_tag=None):

    st.subheader("Download Restored Document")

    corrected = colour_output if colour_output is not None else result["corrected"]
    method = result["method"]
    def download_name(extension):
        if output_tag:
            return f"{Path(filename).stem}_{output_tag}.{extension}"
        return create_export_filename(filename, method, extension)
    def encode(fmt):
        if colour_output is not None:
            return image_bytes(corrected, fmt)
        return export_pdf(corrected) if fmt == "PDF" else export_image(corrected, fmt)

    c1, c2, c3, c4 = st.columns(4)

    with c1:

        st.download_button(
            "Download PNG",
            data=encode("PNG"),
            file_name=download_name("png"),
            mime="image/png",
            use_container_width=True,
            key="restore_download_png"
        )

    with c2:

        st.download_button(
            "Download JPEG",
            data=encode("JPEG"),
            file_name=download_name("jpg"),
            mime="image/jpeg",
            use_container_width=True,
            key="restore_download_jpeg"
        )

    with c3:

        st.download_button(
            "Download PDF",
            data=encode("PDF"),
            file_name=download_name("pdf"),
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
            "Download base method CSV",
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
            "method": output_label or method,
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
    quality,
    colour_output=None,
    output_label=None,
    output_tag=None
):

    st.subheader("Restoration Results")

    st.caption(f'Base method: {result["method"]}')
    if output_label:
        st.caption(f"Displayed output: {output_label}")

    c1, c2 = st.columns(2)

    with c1:

        st.markdown("**Original Document**")

        st.image(
            image,
            use_container_width=True, output_format="PNG"
        )

    with c2:

        st.markdown("**Restored Document**")

        st.image(
            colour_output if colour_output is not None else result["corrected"],
            use_container_width=True, output_format="PNG"
        )

    c1, c2 = st.columns(2)

    c1.metric(
        "Base Processing Time",
        f'{result["processing_time"]:.3f} s'
    )

    c2.metric(
        "Resolution",
        result["resolution"]
    )

    if quality is not None:

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Base RMSE",
            f'{quality["corrected_rmse"]:.2f}'
        )

        c2.metric(
            "Base SSIM",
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
        "Timing, quality metrics, protection mask and CSV refer to the original grayscale "
        "base method. The image downloads and OCR transfer use the displayed output."
    )

    st.divider()

    display_downloads(
        filename, result, quality, colour_output, output_label, output_tag
    )


# =========================================================
# METHOD COMPARISON
# =========================================================

def display_comparison(comparison, reference, image=None):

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
                preserve_colours(image, result["corrected"]) if image is not None else result["corrected"],
                use_container_width=True, output_format="PNG"
            )

            st.caption(
                f'Processing time: '
                f'{result["processing_time"]:.3f} seconds'
            )

    if image is not None:
        st.caption("Colour previews are reconstructed from grayscale results. Metrics and timing remain grayscale-based.")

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

        image = load_full_resolution(uploaded_file)

    except Exception as error:

        st.error(
            f"Unable to load document: {error}"
        )

        return

    source_signature = file_signature(uploaded_file)

    def reset_geometry():
        st.session_state.restore_crop_box = None
        st.session_state.restore_crop_revision += 1
        st.session_state.restore_auto_candidate = None
        st.session_state.restore_auto_edited = None
        st.session_state.restore_corner_revision += 1
        st.session_state.restore_auto_applied = None
        st.session_state.restore_auto_failed = False

    if source_signature != st.session_state.restore_crop_source:
        st.session_state.restore_crop_source = source_signature
        st.session_state.restore_rotation = 0
        reset_geometry()

    uploaded_size = image.size
    st.subheader("Document Orientation")
    left, right, reset = st.columns(3)
    previous_rotation = st.session_state.restore_rotation
    if left.button("↶ Rotate Left", key="restore_rotate_left"):
        st.session_state.restore_rotation = (previous_rotation - 1) % 4
    if right.button("↷ Rotate Right", key="restore_rotate_right"):
        st.session_state.restore_rotation = (previous_rotation + 1) % 4
    if reset.button("Reset Rotation", key="restore_rotate_reset"):
        st.session_state.restore_rotation = 0
    if previous_rotation != st.session_state.restore_rotation:
        reset_geometry()
        st.info("Rotation changed. Select the crop again if needed.")
    rotation = st.session_state.restore_rotation
    image = rotate_quarter_turns(image, rotation)
    st.caption(f"Rotation: {rotation * 90}° clockwise · Full image: {image.width} × {image.height} pixels")
    with st.expander("Orientation preview", expanded=rotation != 0):
        st.image(image, width=350, output_format="PNG")

    crop_box = None
    auto_corners = None
    st.subheader("Crop Document")
    mode = st.radio(
        "Crop mode",
        ["No Crop", "Auto Crop", "Manual Crop"],
        horizontal=True,
        key="restore_crop_mode"
    )

    sharpen = False
    if mode == "Auto Crop":
        sharpen = st.checkbox("Enhance crop sharpness", value=True,
                              disabled=advanced, key="restore_sharpen_crop") and not advanced
        if advanced:
            st.caption("Crop sharpening is disabled in advanced evaluation mode.")
        st.caption(
            "Detect the page, then drag any of its four corners to fine-tune "
            "the crop before applying it."
        )
        detect_col, manual_col, reset_col = st.columns(3)
        if detect_col.button("Detect Document", key="restore_auto_detect"):
            with st.spinner("Detecting document edges..."):
                try:
                    candidate = detect_document_corners(image)
                    if candidate is not None:
                        perspective_crop(image, candidate, ordered=True)
                    st.session_state.restore_auto_candidate = candidate
                    st.session_state.restore_auto_failed = candidate is None
                except Exception:
                    st.session_state.restore_auto_candidate = None
                    st.session_state.restore_auto_failed = True
            st.session_state.restore_auto_edited = None
            st.session_state.restore_corner_revision += 1

        if manual_col.button("Set Corners Manually", key="restore_auto_manual"):
            w, h = image.size
            x1, y1 = round((w-1)*.05), round((h-1)*.05)
            x2, y2 = round((w-1)*.95), round((h-1)*.95)
            st.session_state.restore_auto_candidate = (
                (x1, y1), (x2, y1), (x2, y2), (x1, y2)
            )
            st.session_state.restore_auto_edited = None
            st.session_state.restore_auto_failed = False
            st.session_state.restore_corner_revision += 1

        if reset_col.button("Reset Crop", key="restore_auto_reset"):
            st.session_state.restore_auto_candidate = None
            st.session_state.restore_auto_edited = None
            st.session_state.restore_auto_applied = None
            st.session_state.restore_auto_failed = False
            st.session_state.restore_corner_revision += 1

        candidate = st.session_state.restore_auto_candidate
        if candidate is not None:
            if st.button("Reset Corner Adjustments", key="restore_corner_reset"):
                st.session_state.restore_auto_edited = None
                st.session_state.restore_corner_revision += 1

            numeric = st.checkbox("Use numeric corner controls", key="restore_corner_numeric")
            before, after = st.columns(2)
            with before:
                st.markdown("**Adjust page corners**")
                initial = st.session_state.restore_auto_edited or candidate
                edited = edit_corners(
                    image, initial,
                    key=f"restore_corners_{source_signature}_{st.session_state.restore_corner_revision}",
                    numeric=numeric
                )
                st.session_state.restore_auto_edited = edited

            valid = False
            with after:
                st.markdown("**Crop preview**")
                try:
                    proposed = perspective_crop(image, edited, ordered=True)
                    if sharpen:
                        proposed = sharpen_crop(proposed)
                    st.image(proposed, use_container_width=True, output_format="PNG")
                    st.caption(f"{proposed.width} × {proposed.height} pixels; full-resolution crop")
                    valid = True
                except (ValueError, np.linalg.LinAlgError) as error:
                    st.warning(str(error))
            if st.button("Apply Crop", key="restore_auto_apply", disabled=not valid,
                         type="primary"):
                st.session_state.restore_auto_applied = edited
            if (st.session_state.restore_auto_applied is not None
                    and edited != st.session_state.restore_auto_applied):
                st.info("Corner adjustments are not applied yet. Click Apply Crop to use them.")

        if st.session_state.restore_auto_failed:
            st.warning(
                "A reliable page boundary could not be detected. "
                "Use Set Corners Manually to position the four corners yourself."
            )

        auto_corners = st.session_state.restore_auto_applied
        if auto_corners is not None:
            try:
                image = perspective_crop(image, auto_corners, ordered=True)
                if sharpen:
                    image = sharpen_crop(image)
                st.success(f"Crop applied: {image.width} × {image.height} pixels")
                st.image(image, caption="Document to be restored", use_container_width=True, output_format="PNG")
                st.download_button("Download cropped PNG", image_bytes(image, "PNG"), file_name="cropped_document.png", mime="image/png", key="restore_crop_download")
            except Exception as error:
                st.session_state.restore_auto_applied = None
                auto_corners = None
                st.warning(f"Unable to apply crop: {error}. Using the full image.")
        else:
            st.info("The full image will be used until you apply a crop.")

    elif mode == "Manual Crop":
        st.caption("Drag or resize the rectangle to keep only your document, then click Apply Crop.")
        preview = image.copy()
        preview.thumbnail((650, 650))
        revision = st.session_state.restore_crop_revision
        selection = st_cropper(
            preview, realtime_update=True, box_color="#52745A",
            aspect_ratio=None, return_type="box",
            key=f"restore_cropper_{source_signature}_{revision}"
        )
        left, right = st.columns(2)
        if left.button("Apply Crop", key="restore_apply_crop"):
            if selection:
                sx = image.width / preview.width
                sy = image.height / preview.height
                x1 = max(0, min(image.width, round(selection["left"] * sx)))
                y1 = max(0, min(image.height, round(selection["top"] * sy)))
                x2 = max(0, min(image.width, round((selection["left"] + selection["width"]) * sx)))
                y2 = max(0, min(image.height, round((selection["top"] + selection["height"]) * sy)))
                if x2 - x1 < 32 or y2 - y1 < 32:
                    st.warning("Choose a crop at least 32 × 32 pixels.")
                else:
                    st.session_state.restore_crop_box = (x1, y1, x2, y2)
        if right.button("Reset Crop", key="restore_reset_crop"):
            st.session_state.restore_crop_box = None
            st.session_state.restore_crop_revision += 1
            st.rerun()
        crop_box = st.session_state.restore_crop_box
        if crop_box is not None:
            image = image.crop(crop_box)
            st.image(image, caption=f"Applied crop: {image.width} × {image.height} pixels", use_container_width=True, output_format="PNG")
        else:
            st.info("No crop applied yet. The full image will be used until you apply a crop.")
    signature = (uploaded_file.name, source_signature, rotation, crop_box, auto_corners, bool(sharpen and auto_corners is not None))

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

            reference = load_full_resolution(reference_file)

            if reference.size != uploaded_size:

                st.error(
                    "Ground truth dimensions must "
                    "match the uploaded document."
                )

                return

            reference = rotate_quarter_turns(reference, rotation)
            if auto_corners is not None:
                reference = perspective_crop(reference, auto_corners, image.size, ordered=True)
            elif crop_box is not None:
                reference = reference.crop(crop_box)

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
    output_mode = st.radio(
        "Output colour",
        ["Preserve Original Colours", "Grayscale"],
        horizontal=True, key="restore_colour_mode"
    )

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

    st.subheader("Refine Restoration")
    if advanced:
        style = "Selected Method"
        strength = 100
        st.caption("Advanced evaluation uses the unchanged base method at 100% strength.")
    else:
        style = st.radio(
            "Correction style",
            ["Selected Method", "Gentle Lighting"],
            horizontal=True,
            key="restore_correction_style",
            help="Gentle Lighting estimates broad illumination instead of following text and table lines."
        )
        strength = st.slider(
            "Restoration Strength", 0, 100,
            value=35 if style == "Selected Method" else 70,
            step=5, key=f"restore_strength_{style}"
        )
        if style == "Gentle Lighting":
            st.caption("An independent practical filter for mild or broad shadows. It is not the SCARB research result.")
        st.caption("0% keeps the original; 100% applies the chosen correction fully. Preview updates without rerunning the base method.")

    colour = output_mode == "Preserve Original Colours"
    colour_label = "colour" if colour else "grayscale"
    output_method = "Gentle Lighting" if style == "Gentle Lighting" else result["method"]
    method_slug = "".join(c.lower() if c.isalnum() else "_" for c in output_method).strip("_")
    output_tag = f"{method_slug}_{strength}pct_{colour_label}"
    output_label = f"{output_method} · {strength}% · {colour_label}"
    try:
        output = tuned_output(
            image, result["corrected"], strength,
            gentle=style == "Gentle Lighting", colour=colour
        )
    except ValueError as error:
        st.error(f"Cannot refine the restored image: {error}")
        return

    st.session_state.restored_document = {
        "filename": uploaded_file.name,
        "method": output_label,
        "image": output
    }
    display_results(
        image, result, analysis, uploaded_file.name, quality,
        output, output_label, output_tag
    )

    if comparison is not None:
        with st.expander("Method Comparison — full base corrections"):
            display_comparison(comparison, reference, image if colour else None)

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
