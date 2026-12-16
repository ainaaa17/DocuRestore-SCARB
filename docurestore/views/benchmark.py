
import altair as alt
import pandas as pd
import streamlit as st

from docurestore.benchmark_data import (
    METHOD_ORDER,
    METHOD_COLOURS,
    safe_load_dataset,
    get_graph_path,
    get_visual_path,
    get_headline_statistics,
    get_benchmark_availability,
    compare_methods,
    dataframe_to_csv_bytes,
)


# ==========================================================
# GENERAL HELPERS
# ==========================================================

def load_data(key):

    result = safe_load_dataset(key)

    if not result["success"]:

        st.warning(
            f"Unable to load {key}: "
            f"{result['error']}"
        )

        return None

    return result["data"]


def format_number(value, decimals=2, suffix=""):

    if value is None or pd.isna(value):
        return "N/A"

    return f"{value:,.{decimals}f}{suffix}"


def show_table(dataframe):

    if dataframe is None:
        return

    display = dataframe.copy()

    for column in display.select_dtypes(
        include="number"
    ).columns:

        if "ssim" in column.lower():

            display[column] = display[column].round(4)

        elif not pd.api.types.is_integer_dtype(
            display[column]
        ):

            display[column] = display[column].round(2)

    display.columns = [
        column.replace("_", " ").title()
        for column in display.columns
    ]

    st.dataframe(
        display,
        hide_index=True,
        width="stretch",
    )


def download_table(dataframe, filename, label):

    if dataframe is None:
        return

    st.download_button(
        label=label,
        data=dataframe_to_csv_bytes(dataframe),
        file_name=filename,
        mime="text/csv",
        key=f"benchmark_download_{filename}",
        width="stretch",
    )


def show_graph(key, caption=None):

    path = get_graph_path(key)

    if path is None:

        st.warning(
            f"Research graph unavailable: {key}"
        )

        return

    st.image(
        str(path),
        caption=caption,
        width="stretch",
    )

    with open(path, "rb") as file:

        st.download_button(
            "Download Research Graph",
            data=file.read(),
            file_name=path.name,
            mime="image/png",
            key=f"benchmark_graph_{key}",
            width="stretch",
        )


def show_graph_pair(
    first_key,
    second_key,
    first_caption=None,
    second_caption=None,
):

    left, right = st.columns(2)

    with left:

        show_graph(
            first_key,
            first_caption,
        )

    with right:

        show_graph(
            second_key,
            second_caption,
        )


# ==========================================================
# INTERACTIVE CHARTS
# ==========================================================

def metric_chart(
    dataframe,
    metric,
    title,
    axis_title,
    lower_is_better=True,
    decimals=2,
):

    if dataframe is None:
        return

    if metric not in dataframe.columns:
        return

    chart_data = dataframe[
        ["method", metric]
    ].copy()

    chart_data[metric] = pd.to_numeric(
        chart_data[metric],
        errors="coerce",
    )

    chart_data = chart_data.dropna(
        subset=[metric]
    )

    if chart_data.empty:

        st.info("No valid chart data available.")
        return

    methods = chart_data["method"].tolist()

    chart_data["display_value"] = (
        chart_data[metric].apply(
            lambda value: f"{value:.{decimals}f}"
        )
    )

    chart_data["method"] = (
        chart_data["method"].astype(str)
    )

    colours = [
        METHOD_COLOURS.get(
            method,
            "#60A5FA",
        )
        for method in methods
    ]

    descriptive = metric == "mean_coverage"

    best_value = (
        chart_data[metric].min()
        if lower_is_better
        else chart_data[metric].max()
    )

    chart_data["best"] = (
        chart_data[metric] == best_value
    )

    if "ssim" in metric.lower():

        domain_max = 1.12

    else:

        domain_max = max(
            float(chart_data[metric].max()) * 1.22,
            0.01,
        )

    base = alt.Chart(chart_data).encode(

        y=alt.Y(
            "method:N",
            sort=methods,
            title=None,
            axis=alt.Axis(
                labelLimit=260,
                labelFontSize=12,
                labelColor="#304B36",
            ),
        ),

        x=alt.X(
            f"{metric}:Q",
            title=axis_title,
            scale=alt.Scale(
                domain=[0, domain_max]
            ),
            axis=alt.Axis(
                labelColor="#304B36",
                titleColor="#304B36",
                gridColor="#D5DFD2",
            ),
        ),
    )

    bars = base.mark_bar(
        cornerRadiusEnd=5,
        size=24,
    ).encode(

        color=alt.Color(
            "method:N",
            scale=alt.Scale(
                domain=methods,
                range=colours,
            ),
            legend=None,
        ),

        tooltip=[
            alt.Tooltip(
                "method:N",
                title="Method",
            ),

            alt.Tooltip(
                f"{metric}:Q",
                title=axis_title,
                format=f".{decimals}f",
            ),

            *([] if descriptive else [alt.Tooltip(
                "best:N",
                title="Best value",
            )]),
        ],
    )

    labels = base.mark_text(
        align="left",
        baseline="middle",
        dx=6,
        fontSize=12,
        color="#304B36",
    ).encode(
        text="display_value:N"
    )

    chart = (
        (bars + labels)
        .properties(
            title=title,
            height=max(
                240,
                len(methods) * 44,
            ),
        )
        .configure_view(
            stroke=None
        )
        .configure_axis(
            labelColor="#304B36",
            titleColor="#304B36",
            gridColor="#D5DFD2",
            domainColor="#A4B5A1",
            tickColor="#A4B5A1",
        )
        .configure_title(
            color="#304B36",
            fontSize=15,
            anchor="start",
        )
    )

    st.altair_chart(
        chart,
        width="stretch",
    )

    if descriptive:
        st.caption("Average soft-mask coverage; neither higher nor lower is inherently better.")
        return

    best_methods = chart_data.loc[
        chart_data["best"],
        "method",
    ].tolist()

    direction = (
        "Lower is better"
        if lower_is_better
        else "Higher is better"
    )

    st.caption(
        f"{direction} | Best: "
        f"{', '.join(best_methods)} "
        f"({best_value:.{decimals}f})"
    )


def grouped_chart(
    dataframe,
    category,
    metric,
    title,
    category_order=None,
    lower_is_better=True,
):

    if dataframe is None:
        return

    required = [
        category,
        "method",
        metric,
    ]

    if not all(
        column in dataframe.columns
        for column in required
    ):
        return

    data = dataframe[required].copy()

    data[metric] = pd.to_numeric(
        data[metric],
        errors="coerce",
    )

    data = data.dropna(
        subset=[metric]
    )

    if data.empty:
        return

    methods = [
        method
        for method in METHOD_ORDER
        if method in data["method"].values
    ]

    colours = [
        METHOD_COLOURS[method]
        for method in methods
    ]

    if category_order is None:

        category_order = (
            data[category]
            .drop_duplicates()
            .tolist()
        )

    y_scale = (
        alt.Scale(domain=[0, 1])
        if "ssim" in metric.lower()
        else alt.Scale(zero=True)
    )

    chart = (
        alt.Chart(data)

        .mark_bar(
            cornerRadiusTopLeft=3,
            cornerRadiusTopRight=3,
        )

        .encode(

            x=alt.X(
                f"{category}:N",
                sort=category_order,
                title=None,
                axis=alt.Axis(
                    labelAngle=0,
                    labelColor="#304B36",
                ),
            ),

            xOffset=alt.XOffset(
                "method:N",
                sort=methods,
            ),

            y=alt.Y(
                f"{metric}:Q",
                title=metric.replace(
                    "_", " "
                ).upper(),
                scale=y_scale,
            ),

            color=alt.Color(
                "method:N",
                scale=alt.Scale(
                    domain=methods,
                    range=colours,
                ),
                legend=alt.Legend(
                    title="Method",
                    orient="bottom",
                    columns=2,
                    labelColor="#304B36",
                    titleColor="#304B36",
                ),
            ),

            tooltip=[
                alt.Tooltip(
                    f"{category}:N",
                    title="Category",
                ),

                alt.Tooltip(
                    "method:N",
                    title="Method",
                ),

                alt.Tooltip(
                    f"{metric}:Q",
                    format=".4f",
                ),
            ],
        )

        .properties(
            title=title,
            height=350,
        )

        .configure_view(
            stroke=None
        )

        .configure_axis(
            labelColor="#304B36",
            titleColor="#304B36",
            gridColor="#D5DFD2",
            domainColor="#A4B5A1",
            tickColor="#A4B5A1"
        )

        .configure_title(
            color="#304B36",
            anchor="start",
        )
    )

    st.altair_chart(
        chart,
        width="stretch",
    )

    st.caption(
        "Lower values indicate better performance."
        if lower_is_better
        else "Higher values indicate better performance."
    )


# ==========================================================
# SCARB COMPARISON TABLE
# ==========================================================

def comparison_table(
    dataframe,
    metric,
    metric_name,
    lower_is_better=True,
):

    if dataframe is None:
        return

    records = []

    for method in METHOD_ORDER:

        if method == "Proposed SCARB":
            continue

        result = compare_methods(
            dataframe,
            metric,
            proposed="Proposed SCARB",
            baseline=method,
            lower_is_better=lower_is_better,
        )

        if result is None:
            continue

        difference = result[
            "absolute_improvement"
        ]

        if abs(difference) < 1e-9:

            outcome = "Equal"

        elif difference > 0:

            outcome = "SCARB better"

        else:

            outcome = "Baseline better"

        record = {
            "Baseline": method,
            f"Baseline {metric_name}":
                result["baseline_value"],
            f"SCARB {metric_name}":
                result["proposed_value"],
            "Absolute improvement":
                difference,
            "Outcome": outcome,
        }

        if lower_is_better:

            record["Relative improvement (%)"] = (
                result[
                    "relative_improvement_percent"
                ]
            )

        records.append(record)

    if not records:
        return

    result_table = pd.DataFrame(records)

    numeric_columns = (
        result_table.select_dtypes(
            include="number"
        ).columns
    )

    result_table[numeric_columns] = (
        result_table[numeric_columns].round(4)
    )

    st.dataframe(
        result_table,
        hide_index=True,
        width="stretch",
    )

    st.caption(
        "Positive improvement favours SCARB. "
        "Negative improvement favours the baseline."
    )


# ==========================================================
# BENCHMARK HEADER
# ==========================================================

def render_header():

    st.title("Research Benchmark")

    st.caption(
        "Experimental evaluation, comparative analysis "
        "and research evidence for DocuRestore."
    )

    st.info(
        "This workspace displays previously recorded "
        "experimental results. It does not rerun "
        "restoration algorithms or use the Gemini API."
    )

    st.markdown("### What did we find?")
    st.write(
        "SCARB helps preserve graphical shading compared with standard "
        "rolling-ball correction. Morphological correction performed best "
        "on the overall image metrics in this benchmark, while standard "
        "rolling-ball achieved the lowest mean OCR error. No single method "
        "is best for every document."
    )
    with st.expander("How to read the research results"):
        st.markdown(
            "- **RMSE (lower is better):** pixel intensity error compared with the reference image.\n"
            "- **SSIM (higher is better):** structural similarity to the reference; 1 indicates identical structure and intensities under the metric.\n"
            "- **CER (lower is better):** character recognition errors relative to reviewed reference text.\n"
            "- **Mask coverage:** average soft graphical mask value expressed as a percentage; not an accuracy score.\n"
            "- **Ablation study:** compares versions of SCARB with selected components removed."
        )
        st.caption("These are sample-specific research measurements, not guaranteed results for new uploads.")

    statistics = get_headline_statistics()

    columns = st.columns(4)

    headline_metrics = [
        (
            "Clean Test Images",
            "test_images",
        ),
        (
            "Evaluated Approaches",
            "evaluated_methods",
        ),
        (
            "Graphical Regions",
            "graphical_regions",
        ),
        (
            "OCR Documents",
            "ocr_documents",
        ),
    ]

    for column, item in zip(
        columns,
        headline_metrics,
    ):

        label, key = item

        with column:

            st.metric(
                label,
                format_number(
                    statistics.get(key),
                    decimals=0,
                ),
                border=True,
            )

    first, second, third = st.columns(3)

    with first:

        st.metric(
            "Full-image RMSE Reduction",
            format_number(
                statistics.get(
                    "full_rmse_improvement"
                ),
                suffix="%",
            ),
            help=(
                "SCARB compared with standard "
                "rolling-ball correction."
            ),
            border=True,
        )

    with second:

        st.metric(
            "Graphical RMSE Reduction",
            format_number(
                statistics.get(
                    "graphics_rmse_improvement"
                ),
                suffix="%",
            ),
            help=(
                "SCARB compared with rolling-ball "
                "using six graphical content groups."
            ),
            border=True,
        )

    with third:

        st.metric(
            "OCR Error Reduction",
            format_number(
                statistics.get(
                    "ocr_fsenet_improvement"
                ),
                suffix="%",
            ),
            help=(
                "SCARB compared with FSENet "
                "using mean CER across eight documents."
            ),
            border=True,
        )

    st.caption(
        "The three improvements use different evaluation "
        "settings and baselines. They must not be interpreted "
        "as a single overall accuracy score."
    )

    st.divider()


# ==========================================================
# TAB 1: OVERALL PERFORMANCE
# ==========================================================

def render_overall():

    st.header("Overall Restoration Performance")

    st.write(
        "Standardised full-image evaluation across "
        "37 retained test images using six approaches, "
        "including the unprocessed original."
    )

    summary = load_data(
        "overall_summary"
    )

    if summary is None:
        return

    left, right = st.columns(2)

    with left:

        metric_chart(
            summary,
            "mean_rmse",
            "Mean RMSE Comparison",
            "RMSE",
        )

    with right:

        metric_chart(
            summary,
            "mean_ssim",
            "Mean SSIM Comparison",
            "SSIM",
            lower_is_better=False,
            decimals=4,
        )

    st.subheader(
        "Full-image Experimental Results"
    )

    show_table(summary)

    download_table(
        summary,
        "benchmark_summary.csv",
        "Download Overall Results CSV",
    )

    st.divider()

    st.subheader(
        "Processing Time"
    )

    time_data = summary[
        summary["method"] != "Original"
    ].copy()

    metric_chart(
        time_data,
        "mean_previous_processing_time",
        "Previously Recorded Processing Time",
        "Seconds",
        decimals=3,
    )

    st.caption(
        "Processing times were collected during previous "
        "experiments. Differences in implementation and "
        "execution environments limit direct runtime comparisons."
    )

    st.divider()

    st.subheader(
        "SCARB Relative Performance"
    )

    comparison_table(
        summary,
        "mean_rmse",
        "RMSE",
    )

    st.info(
        "Morphological K11 achieves the best mean "
        "full-image RMSE and SSIM in this benchmark. "
        "SCARB improves on standard rolling-ball and "
        "FSENet in full-image RMSE, but does not outperform "
        "every evaluated method."
    )

    with st.expander(
        "View SSIM Comparison"
    ):

        comparison_table(
            summary,
            "mean_ssim",
            "SSIM",
            lower_is_better=False,
        )

    with st.expander(
        "View Research Graphs"
    ):

        show_graph_pair(
            "overall_rmse",
            "overall_ssim",
        )

        show_graph_pair(
            "overall_rmse_distribution",
            "overall_ssim_distribution",
        )

        show_graph_pair(
            "overall_paired",
            "overall_improvement",
        )

        show_graph(
            "overall_time"
        )

    with st.expander(
        "View Individual Image Results"
    ):

        details = load_data(
            "overall_details"
        )

        show_table(details)

        download_table(
            details,
            "benchmark_details.csv",
            "Download Individual Results CSV",
        )


# ==========================================================
# TAB 2: GRAPHICAL PRESERVATION
# ==========================================================

def render_graphical():

    st.header(
        "Graphical Content Preservation"
    )

    st.write(
        "Evaluates restoration quality within manually "
        "selected photographs, charts and shaded regions."
    )

    first, second, third = st.columns(3)

    with first:

        st.metric(
            "Graphical Regions",
            11,
            border=True,
        )

    with second:

        st.metric(
            "Documents",
            7,
            border=True,
        )

    with third:

        st.metric(
            "Content Groups",
            6,
            border=True,
        )

    aggregation = st.radio(
        "Evaluation aggregation",
        [
            "Content-group level",
            "Document level",
            "Individual region level",
        ],
        horizontal=True,
        key="benchmark_roi_aggregation",
    )

    dataset_mapping = {
        "Content-group level": "roi_content",
        "Document level": "roi_document",
        "Individual region level": "roi_region",
    }

    summary = load_data(
        dataset_mapping[aggregation]
    )

    if summary is None:
        return

    st.caption(
        "Content-group aggregation is the primary "
        "graphical evaluation because it reduces the "
        "influence of known repeated document content."
    )

    left, right = st.columns(2)

    with left:

        metric_chart(
            summary,
            "mean_rmse",
            "Graphical RMSE",
            "RMSE",
        )

    with right:

        metric_chart(
            summary,
            "mean_ssim",
            "Graphical SSIM",
            "SSIM",
            lower_is_better=False,
            decimals=4,
        )

    show_table(summary)

    download_table(
        summary,
        f"{dataset_mapping[aggregation]}_summary.csv",
        "Download Graphical Results CSV",
    )

    st.subheader(
        "SCARB Graphical RMSE Comparison"
    )

    comparison_table(
        summary,
        "mean_rmse",
        "RMSE",
    )

    st.info(
        "At content-group level, SCARB achieves lower "
        "graphical RMSE than all evaluated classical "
        "restoration methods. FSENet achieves better "
        "graphical RMSE and SSIM than SCARB."
    )

    st.divider()

    st.subheader(
        "Performance by Graphical Category"
    )

    category_data = load_data(
        "roi_category"
    )

    if category_data is not None:

        metric = st.radio(
            "Graphical category metric",
            ["RMSE", "SSIM"],
            horizontal=True,
            key="benchmark_roi_category_metric",
        )

        grouped_chart(
            category_data,
            "graphics_type",
            (
                "mean_rmse"
                if metric == "RMSE"
                else "mean_ssim"
            ),
            f"Graphical Category {metric}",
            category_order=[
                "photograph",
                "pie_chart",
                "shaded_box",
            ],
            lower_is_better=(
                metric == "RMSE"
            ),
        )

        show_table(category_data)

        download_table(
            category_data,
            "graphical_category_summary.csv",
            "Download Graphical Category CSV",
        )

    st.warning(
        "The graphical evaluation contains only "
        "11 manually selected regions. Results are "
        "exploratory and measure grayscale restoration "
        "quality rather than colour preservation."
    )

    with st.expander(
        "View Graphical Research Graphs"
    ):

        show_graph_pair(
            "roi_rmse",
            "roi_ssim",
        )

        show_graph_pair(
            "roi_category_rmse",
            "roi_category_ssim",
        )

        show_graph_pair(
            "roi_region_rmse",
            "roi_improvement",
        )

        show_graph(
            "roi_fsenet"
        )

    with st.expander(
        "View Individual Graphical Regions"
    ):

        details = load_data(
            "roi_details"
        )

        show_table(details)

        download_table(
            details,
            "graphical_roi_details.csv",
            "Download Individual ROI Results",
        )

        manifest = load_data(
            "roi_manifest"
        )

        st.subheader(
            "ROI Annotation Manifest"
        )

        show_table(manifest)

        download_table(
            manifest,
            "graphics_roi_manifest.csv",
            "Download ROI Annotations",
        )


# ==========================================================
# TAB 3: OCR PERFORMANCE
# ==========================================================

def render_ocr():

    st.header(
        "OCR Readability Evaluation"
    )

    st.write(
        "Evaluates whether shadow removal improves "
        "text recognition using Tesseract OCR and "
        "manually reviewed reference text."
    )

    summary = load_data(
        "ocr_summary"
    )

    if summary is None:
        return

    first, second, third = st.columns(3)

    with first:

        st.metric(
            "Evaluation Documents",
            8,
            border=True,
        )

    with second:

        st.metric(
            "Evaluated Approaches",
            6,
            border=True,
        )

    with third:

        st.metric(
            "OCR Evaluations",
            48,
            border=True,
        )

    left, right = st.columns(2)

    with left:

        metric_chart(
            summary,
            "mean_cer_percent",
            "Mean Character Error Rate",
            "CER (%)",
        )

    with right:

        metric_chart(
            summary,
            "weighted_cer_percent",
            "Weighted Character Error Rate",
            "CER (%)",
        )

    show_table(summary)

    download_table(
        summary,
        "extended_ocr_summary.csv",
        "Download OCR Summary CSV",
    )

    with st.expander(
        "Understanding Character Error Rate"
    ):

        st.latex(
            r"CER = \frac{S+D+I}{N}\times100"
        )

        st.write(
            """
            - S: Character substitutions.
            - D: Character deletions.
            - I: Character insertions.
            - N: Number of reference characters.
            """
        )

        st.write(
            "Mean CER averages document-level CER values. "
            "Weighted CER accounts for the total number "
            "of reference characters."
        )

    st.subheader(
        "SCARB OCR Performance Comparison"
    )

    comparison_table(
        summary,
        "mean_cer_percent",
        "CER (%)",
    )

    st.info(
        "SCARB reduces mean CER compared with "
        "Morphological K11 and FSENet. Standard "
        "rolling-ball achieves a slightly lower mean "
        "CER than SCARB in this eight-document evaluation."
    )

    st.warning(
        "These results use Tesseract OCR output before "
        "any Gemini-based text correction. OCR confidence "
        "scores are not equivalent to recognition accuracy."
    )

    with st.expander(
        "View OCR Research Graphs"
    ):

        show_graph_pair(
            "ocr_mean",
            "ocr_weighted",
        )

        show_graph_pair(
            "ocr_document",
            "ocr_fsenet",
        )

        show_graph_pair(
            "ocr_improvement",
            "ocr_paired",
        )

    with st.expander(
        "View Individual OCR Results"
    ):

        details = load_data(
            "ocr_details"
        )

        show_table(details)

        download_table(
            details,
            "extended_ocr_details.csv",
            "Download Individual OCR Results",
        )


# ==========================================================
# TAB 4: ABLATION STUDY
# ==========================================================

def render_ablation():

    st.header(
        "SCARB Ablation Study"
    )

    st.write(
        "Investigates how individual algorithm components "
        "contribute to restoration performance."
    )

    full = load_data(
        "ablation_full"
    )

    content = load_data(
        "ablation_content"
    )

    if full is None:
        return

    with st.expander(
        "Ablation Configuration Definitions",
        expanded=False,
    ):

        definitions = pd.DataFrame([
            {
                "Configuration": "A",
                "Description":
                    "Standard rolling-ball correction",
            },
            {
                "Configuration": "B",
                "Description":
                    "Without additional selective filters",
            },
            {
                "Configuration": "C",
                "Description":
                    "Without thickness filtering",
            },
            {
                "Configuration": "D",
                "Description":
                    "Without aspect-ratio and extent filtering",
            },
            {
                "Configuration": "E",
                "Description":
                    "Without Gaussian mask smoothing",
            },
            {
                "Configuration": "F",
                "Description":
                    "Full proposed SCARB",
            },
        ])

        show_table(definitions)

    left, right = st.columns(2)

    with left:

        metric_chart(
            full,
            "mean_rmse",
            "Full-image Ablation RMSE",
            "RMSE",
        )

    with right:

        metric_chart(
            full,
            "mean_ssim",
            "Full-image Ablation SSIM",
            "SSIM",
            lower_is_better=False,
            decimals=4,
        )

    show_table(full)

    download_table(
        full,
        "ablation_full_summary.csv",
        "Download Full-image Ablation Results",
    )

    st.divider()

    st.subheader(
        "Graphical Content Ablation"
    )

    if content is not None:

        left, right = st.columns(2)

        with left:

            metric_chart(
                content,
                "mean_rmse",
                "Graphical Ablation RMSE",
                "RMSE",
            )

        with right:

            metric_chart(
                content,
                "mean_ssim",
                "Graphical Ablation SSIM",
                "SSIM",
                lower_is_better=False,
                decimals=4,
            )

        show_table(content)

        download_table(
            content,
            "ablation_roi_content_summary.csv",
            "Download Graphical Ablation Results",
        )

    st.subheader(
        "Component Contributions"
    )

    contributions = load_data(
        "ablation_contributions"
    )

    show_table(contributions)

    download_table(
        contributions,
        "component_contributions.csv",
        "Download Component Contributions",
    )

    st.info(
        "Full SCARB achieves the best full-image "
        "RMSE and SSIM among the evaluated ablation "
        "configurations. Removing thickness filtering "
        "achieves slightly better graphical RMSE, "
        "demonstrating a trade-off between selective "
        "protection and overall restoration quality."
    )

    st.caption(
        "Ablation ROI measurements use floating-point "
        "restored arrays. Minor differences from the "
        "saved-image graphical evaluation are expected."
    )

    with st.expander(
        "View Mask Coverage and Processing Time"
    ):

        metric_chart(
            full,
            "mean_coverage",
            "Mean Soft Mask Coverage",
            "Coverage (%)",
        )

        st.caption(
            "Mask coverage is descriptive. A smaller "
            "mask is not necessarily a better mask."
        )

        metric_chart(
            full,
            "mean_time",
            "Ablation Processing Time",
            "Seconds",
            decimals=3,
        )

    with st.expander(
        "View Ablation Research Graphs"
    ):

        show_graph_pair(
            "ablation_rmse",
            "ablation_ssim",
        )

        show_graph_pair(
            "ablation_roi_rmse",
            "ablation_roi_ssim",
        )

        show_graph_pair(
            "ablation_time",
            "ablation_coverage",
            second_caption="Descriptive mask coverage only. Any highlighted minimum in the original figure is not a quality ranking.",
        )

        show_graph(
            "ablation_contributions"
        )


# ==========================================================
# TAB 5: SHADOW ROBUSTNESS
# ==========================================================

def render_robustness():

    st.header(
        "Shadow Robustness Evaluation"
    )

    st.write(
        "Examines restoration performance under "
        "different degradation conditions."
    )

    severity_tab, stress_tab = st.tabs([
        "Dataset Degradation Severity",
        "Synthetic Shadow Stress Test",
    ])

    with severity_tab:

        st.subheader(
            "Dataset Degradation Severity"
        )

        st.caption(
            "Images are grouped using original-image "
            "RMSE as a proxy for degradation severity, "
            "not as a direct physical shadow measurement."
        )

        summary = load_data(
            "severity_summary"
        )

        if summary is not None:

            columns = st.columns(3)

            for column, level in zip(
                columns,
                ["Low", "Medium", "High"],
            ):

                group = summary[
                    summary["severity"] == level
                ]

                count = (
                    int(group["image_count"].max())
                    if not group.empty
                    else 0
                )

                with column:

                    st.metric(
                        f"{level} Degradation",
                        count,
                        border=True,
                    )

            metric = st.radio(
                "Degradation metric",
                ["RMSE", "SSIM"],
                horizontal=True,
                key="benchmark_severity_metric",
            )

            grouped_chart(
                summary,
                "severity",
                (
                    "mean_rmse"
                    if metric == "RMSE"
                    else "mean_ssim"
                ),
                f"Degradation Severity: {metric}",
                category_order=[
                    "Low",
                    "Medium",
                    "High",
                ],
                lower_is_better=(
                    metric == "RMSE"
                ),
            )

            show_table(summary)

            download_table(
                summary,
                "severity_summary.csv",
                "Download Severity Results",
            )

        st.info(
            "SCARB shows its largest RMSE improvement "
            "over standard rolling-ball in the high "
            "degradation group. Morphological correction "
            "achieves lower mean RMSE across all three "
            "groups."
        )

        with st.expander(
            "View Severity Research Graphs"
        ):

            show_graph_pair(
                "severity_rmse",
                "severity_ssim",
            )

    with stress_tab:

        st.subheader(
            "Synthetic Shadow Stress Test"
        )

        st.write(
            "Ten reference documents were used to "
            "generate artificial shadows at three "
            "different strengths."
        )

        first, second, third = st.columns(3)

        with first:

            st.metric(
                "Reference Documents",
                10,
                border=True,
            )

        with second:

            st.metric(
                "Shadow Strengths",
                3,
                border=True,
            )

        with third:

            st.metric(
                "Synthetic Images",
                30,
                border=True,
            )

        summary = load_data(
            "stress_summary"
        )

        if summary is not None:

            metric = st.radio(
                "Synthetic shadow metric",
                ["RMSE", "SSIM"],
                horizontal=True,
                key="benchmark_stress_metric",
            )

            grouped_chart(
                summary,
                "shadow_level",
                (
                    "mean_rmse"
                    if metric == "RMSE"
                    else "mean_ssim"
                ),
                f"Synthetic Shadow Strength: {metric}",
                category_order=[
                    "mild",
                    "moderate",
                    "severe",
                ],
                lower_is_better=(
                    metric == "RMSE"
                ),
            )

            show_table(summary)

            download_table(
                summary,
                "stress_summary.csv",
                "Download Synthetic Shadow Results",
            )

        st.warning(
            "SCARB improves on rolling-ball RMSE under "
            "mild and moderate synthetic shadows, but "
            "does not improve under severe synthetic "
            "shadows. These 30 images represent repeated "
            "conditions applied to ten documents, "
            "not 30 independent documents."
        )

        with st.expander(
            "View Synthetic Shadow Research Graphs"
        ):

            show_graph_pair(
                "stress_rmse",
                "stress_ssim",
            )


# ==========================================================
# TAB 6: VISUAL COMPARISON
# ==========================================================

def render_visual():

    st.header(
        "Visual Restoration Comparison"
    )

    st.write(
        "Inspect representative examples to understand "
        "where SCARB succeeds and where it struggles."
    )

    cases = {
        "Best Case": {
            "key": "best_case",
            "filename": "13602.png",
            "description": (
                "SCARB retains important pie-chart "
                "intensity that other classical methods "
                "partially remove."
            ),
        },

        "Worst Case": {
            "key": "worst_case",
            "filename": "14000.png",
            "description": (
                "SCARB produces higher RMSE than "
                "standard rolling-ball. Excessive "
                "protection may retain unwanted shadows."
            ),
        },

        "Typical Case": {
            "key": "typical_case",
            "filename": "13502.png",
            "description": (
                "SCARB produces results close to "
                "standard rolling-ball, while "
                "morphological correction performs "
                "better in full-image metrics."
            ),
        },

        "Highest Graphics Coverage": {
            "key": "graphics_case",
            "filename": "14056.png",
            "description": (
                "Illustrates that higher detected "
                "graphics coverage does not guarantee "
                "better restoration performance."
            ),
        },
    }

    selected = st.selectbox(
        "Select visual comparison case",
        list(cases.keys()),
        key="benchmark_visual_case",
    )

    case = cases[selected]

    st.subheader(selected)

    st.caption(
        f"Document: {case['filename']}"
    )

    st.write(
        case["description"]
    )

    path = get_visual_path(
        case["key"]
    )

    if path is None:

        st.warning(
            "Visual comparison image unavailable."
        )

    else:

        st.image(
            str(path),
            width="stretch",
        )

        with open(path, "rb") as file:

            st.download_button(
                "Download Visual Comparison",
                data=file.read(),
                file_name=path.name,
                mime="image/png",
                key=(
                    f"benchmark_visual_"
                    f"{case['key']}"
                ),
                width="stretch",
            )

    st.caption(
        "These visual cases compare the classical "
        "restoration methods. The original and reference "
        "may be displayed in colour, while restored "
        "outputs and evaluation metrics use grayscale."
    )

    with st.expander(
        "View Selected Case Manifest"
    ):

        manifest = load_data(
            "visual_cases"
        )

        show_table(manifest)

        download_table(
            manifest,
            "selected_cases.csv",
            "Download Visual Case Manifest",
        )


# ==========================================================
# TAB 7: RESEARCH FINDINGS
# ==========================================================

def render_findings():

    st.header(
        "Research Findings and Limitations"
    )

    statistics = get_headline_statistics()

    st.subheader(
        "Key Experimental Findings"
    )

    left, right = st.columns(2)

    with left:

        with st.container(border=True):

            st.markdown(
                "#### Full-image Restoration"
            )

            st.metric(
                "RMSE reduction vs rolling-ball",
                format_number(
                    statistics.get(
                        "full_rmse_improvement"
                    ),
                    suffix="%",
                ),
            )

            st.write(
                "SCARB improves the rolling-ball "
                "baseline through selective "
                "graphical protection."
            )

        with st.container(border=True):

            st.markdown(
                "#### Graphical Preservation"
            )

            st.metric(
                "RMSE reduction vs rolling-ball",
                format_number(
                    statistics.get(
                        "graphics_rmse_improvement"
                    ),
                    suffix="%",
                ),
            )

            st.write(
                "SCARB achieves the lowest graphical "
                "RMSE among the evaluated classical "
                "restoration approaches."
            )

    with right:

        with st.container(border=True):

            st.markdown(
                "#### OCR Readability"
            )

            st.metric(
                "Mean CER reduction vs FSENet",
                format_number(
                    statistics.get(
                        "ocr_fsenet_improvement"
                    ),
                    suffix="%",
                ),
            )

            st.write(
                "SCARB improves OCR readability "
                "relative to FSENet in the "
                "selected OCR evaluation."
            )

        with st.container(border=True):

            st.markdown(
                "#### Classical Processing"
            )

            st.write(
                "SCARB uses deterministic image "
                "processing operations and requires "
                "no model training."
            )

            st.write(
                "Gemini is an optional downstream "
                "document understanding feature."
            )

    st.divider()

    st.subheader(
        "Method Selection Guidance"
    )

    guidance = pd.DataFrame([
        {
            "Method": "Uniform Brightening",
            "Suitable use":
                "Simple global brightness adjustment",
            "Limitation":
                "Does not model spatially varying shadows",
        },
        {
            "Method": "Rolling-ball R10",
            "Suitable use":
                "Classical restoration and OCR readability",
            "Limitation":
                "May remove important graphical intensity",
        },
        {
            "Method": "Morphological K11",
            "Suitable use":
                "General full-image restoration",
            "Limitation":
                "May alter graphical regions",
        },
        {
            "Method": "Proposed SCARB",
            "Suitable use":
                "Selective graphical content protection",
            "Limitation":
                "Incorrect masks may preserve shadows",
        },
        {
            "Method": "FSENet",
            "Suitable use":
                "External learned-method comparison",
            "Limitation":
                "Not integrated as a restoration option",
        },
    ])

    show_table(guidance)

    st.caption(
        "Method recommendations are heuristic and "
        "based on observed experimental behaviour. "
        "They do not guarantee the best result for "
        "every uploaded document."
    )

    st.divider()

    st.subheader(
        "Research Limitations"
    )

    st.markdown(
        """
        - The full-image benchmark contains 37 retained
          test images.
        - The graphical evaluation contains only
          11 manually selected regions from seven
          documents and six known content groups.
        - OCR evaluation uses eight selected documents.
        - SCARB does not guarantee improvement for
          every document.
        - Graphical detection can incorrectly classify
          text or shadow structures as graphical content.
        - Fixed pixel-based parameters may behave
          differently at other image resolutions.
        - Restoration and evaluation are grayscale-based.
        - Synthetic shadows do not fully represent
          real-world smartphone capture conditions.
        - FSENet comparisons are limited to the
          evaluated dataset subset and implementation.
        - External model training-data overlap has
          not been conclusively established.
        - Gemini responses may contain errors and
          require human verification.
        """
    )

    st.warning(
        "The experimental findings do not establish "
        "universal state-of-the-art superiority. "
        "Different methods perform better under "
        "different evaluation objectives."
    )

    st.divider()

    st.subheader(
        "Research Data Availability"
    )

    availability = get_benchmark_availability()

    first, second, third = st.columns(3)

    with first:

        st.metric(
            "Registered Files",
            availability["total_files"],
            border=True,
        )

    with second:

        st.metric(
            "Available Files",
            availability["available_files"],
            border=True,
        )

    with third:

        st.metric(
            "Missing Files",
            availability["missing_files"],
            border=True,
        )

    if availability["all_available"]:

        st.success(
            "All registered experimental files "
            "are available."
        )

    else:

        st.warning(
            "Some experimental files are missing."
        )

    with st.expander(
        "View Research File Inventory"
    ):

        show_table(
            availability["details"]
        )

        download_table(
            availability["details"],
            "research_file_inventory.csv",
            "Download Research File Inventory",
        )

    st.subheader(
        "Research Conclusion"
    )

    st.write(
        "SCARB demonstrates that selective graphical "
        "protection can improve standard rolling-ball "
        "document shadow correction without model "
        "training. Its main contribution is the "
        "investigation of the trade-off between "
        "full-image restoration and graphical content "
        "preservation. The results support using "
        "different restoration methods according to "
        "document characteristics and user priorities."
    )


# ==========================================================
# MAIN BENCHMARK PAGE
# ==========================================================

def render():

    render_header()

    tabs = st.tabs([
        "Overall Performance",
        "Graphical Preservation",
        "OCR Performance",
        "Ablation Study",
        "Shadow Robustness",
        "Visual Comparison",
        "Research Findings",
    ])

    with tabs[0]:
        render_overall()

    with tabs[1]:
        render_graphical()

    with tabs[2]:
        render_ocr()

    with tabs[3]:
        render_ablation()

    with tabs[4]:
        render_robustness()

    with tabs[5]:
        render_visual()

    with tabs[6]:
        render_findings()

    st.divider()

    st.caption(
        "DocuRestore Research Benchmark | "
        "CSC649 Group Project | "
        "Classical Image Processing and "
        "Document Intelligence"
    )


# Compatibility with different app navigation names.

def show():
    render()


def show_benchmark():
    render()


def render_benchmark():
    render()


def render_page():
    render()


def show_page():
    render()
