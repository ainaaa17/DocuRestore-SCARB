
import streamlit as st

from docurestore.styles import feature_card


def navigate(page):

    st.session_state["navigation"] = page


def render():

    # ==========================================
    # HERO SECTION
    # ==========================================


    st.html("""
        <div class="hero-section">
            <div class="hero-title">
                Welcome to DocuRestore
            </div>

            <div class="hero-description">
                An intelligent document restoration
                platform designed to remove unwanted
                shadows, preserve graphical content,
                improve readability and support
                document digitisation.
            </div>

            <br>

            <div style="color:#45674C;font-weight:600;">
                Powered by Selective Content-Aware
                Rolling-Ball Correction (SCARB)
            </div>
        </div>
    """)


    button1, button2, empty = st.columns(
        [1, 1, 2]
    )

    with button1:

        st.button(
            "Restore a Document",
            type="primary",
            on_click=navigate,
            args=("Restore Document",)
        )

    with button2:

        st.button(
            "Explore Research",
            on_click=navigate,
            args=("Research Benchmark",)
        )

    # ==========================================
    # APPLICATION FEATURES
    # ==========================================

    st.divider()

    st.subheader("Document Workspace")

    st.caption(
        "Choose a tool to restore, digitise or understand your documents."
    )

    c1, c2 = st.columns(2)

    with c1:

        feature_card(
            "📄",
            "Document Restoration",
            "Remove unwanted document shadows "
            "using four classical image processing "
            "methods, including the proposed SCARB."
        )

        st.button(
            "Open Restoration",
            key="open_restore",
            on_click=navigate,
            args=("Restore Document",)
        )

    with c2:

        feature_card(
            "📚",
            "Batch Processing",
            "Process multiple document images "
            "and export restored documents "
            "through a single workspace."
        )

        st.button(
            "Open Batch Processing",
            key="open_batch",
            on_click=navigate,
            args=("Batch Processing",)
        )

    c3, c4 = st.columns(2)

    with c3:

        feature_card(
            "🔍",
            "OCR Extraction",
            "Extract readable text from "
            "document images using "
            "optical character recognition."
        )

        st.button(
            "Open OCR",
            key="open_ocr",
            on_click=navigate,
            args=("OCR Extraction",)
        )

    st.write("")

    with c4:

        feature_card(
            "✨",
            "AI Assistant",
            "Summarise extracted document text "
            "and ask questions about "
            "document content."
        )

        st.button(
            "Open AI Assistant",
            key="open_ai",
            on_click=navigate,
            args=("AI Assistant",)
        )

    st.divider()
    st.subheader("Research & Information")
    st.caption("Optional technical information and experimental evidence.")
    c5, c6 = st.columns(2)

    with c5:

        feature_card(
            "📊",
            "Research Benchmark",
            "Explore experimental comparisons, "
            "graphical preservation, OCR accuracy "
            "and ablation study results."
        )

        st.button(
            "Explore Benchmark",
            key="open_benchmark",
            on_click=navigate,
            args=("Research Benchmark",)
        )

    with c6:

        feature_card(
            "⚙️",
            "About SCARB",
            "Understand the proposed algorithm, "
            "its processing pipeline, "
            "advantages and limitations."
        )

        st.button(
            "Learn About SCARB",
            key="open_about",
            on_click=navigate,
            args=("About SCARB",)
        )

    # ==========================================
    # PROJECT STATISTICS
    # ==========================================

    st.divider()

    with st.expander("Research statistics and highlights"):
        st.subheader("Research at a Glance")

        col1, col2, col3, col4 = st.columns(4)

        col1.metric(
            "Restoration Methods",
            "4"
        )

        col2.metric(
            "Clean Test Images",
            "37"
        )

        col3.metric(
            "Evaluated Approaches",
            "6"
        )

        col4.metric(
            "Graphical Regions",
            "11"
        )

        st.caption(
            "Research statistics from the project's "
            "dataset and experimental evaluations."
        )

        # ==========================================
        # RESEARCH HIGHLIGHTS
        # ==========================================

        st.divider()

        st.subheader("SCARB Research Highlights")

        r1, r2, r3 = st.columns(3)

        r1.metric(
            "Lower Full-image Error",
            "7.35%",
            help=(
                "Relative reduction compared with "
                "standard rolling-ball on the "
                "37-image cleaned test subset."
            )
        )

        r2.metric(
            "Lower Graphical Error",
            "33.27%",
            help=(
                "Relative reduction compared with "
                "rolling-ball using graphical "
                "content-group aggregation."
            )
        )

        r3.metric(
            "Lower OCR Error",
            "34.98%",
            help=(
                "Relative mean CER reduction "
                "compared with FSENet across "
                "eight evaluated documents."
            )
        )

        st.caption(
            "These percentages represent different "
            "experimental evaluations and baselines. "
            "They are not guaranteed improvements "
            "for every uploaded document."
        )

        st.info(
            "SCARB is a training-free classical "
            "restoration method. FSENet is included "
            "as an external deep-learning benchmark, "
            "not as part of the proposed algorithm."
        )
