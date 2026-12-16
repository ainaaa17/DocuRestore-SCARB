import streamlit as st

from docurestore.config import (
    APP_NAME,
    APP_SUBTITLE,
    PAGES
)

from docurestore.styles import (
    apply_styles,
    show_footer
)

from docurestore.views import (
    overview,
    restore,
    batch,
    ocr_page,
    ai_page,
    benchmark,
    about
)


# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title=f"{APP_NAME} | {APP_SUBTITLE}",
    page_icon="\U0001F4C4",
    layout="wide",
    initial_sidebar_state="expanded"
)

apply_styles()


# ==========================================
# 2. SESSION STATE
# ==========================================

if "navigation" not in st.session_state:

    st.session_state["navigation"] = "Overview"


# ==========================================
# 3. SIDEBAR NAVIGATION
# ==========================================

with st.sidebar:

    st.html("""
        <div class="brand-title">
            DocuRestore
        </div>

        <div class="brand-subtitle">
            Intelligent Document Restoration
        </div>
    """)

    st.divider()

    st.caption("WORKSPACE")

    for page in PAGES:
        if page in ("Research Benchmark", "About SCARB"):
            continue
        st.button(
            page,
            key=f"nav_{page}",
            type="primary" if st.session_state["navigation"] == page else "secondary",
            on_click=overview.navigate,
            args=(page,)
        )

    st.divider()
    st.caption("RESEARCH & INFORMATION")

    for page in ("Research Benchmark", "About SCARB"):
        st.button(
            page,
            key=f"nav_{page}",
            type="primary" if st.session_state["navigation"] == page else "secondary",
            on_click=overview.navigate,
            args=(page,)
        )

    st.divider()

    st.caption("RESTORATION ENGINE")

    st.write("**SCARB Algorithm**")

    st.caption(
        "Selective Content-Aware "
        "Rolling-Ball Correction"
    )

    st.write("Classical image processing")

    st.write("No model training required")

    st.divider()

    st.caption("APPLICATION STATUS")

    st.info("Development prototype")

    st.divider()

    st.caption("CSC649 Group Project")


selected_page = st.session_state["navigation"]


# ==========================================
# 5. PAGE ROUTING
# ==========================================

if selected_page == "Overview":

    overview.render()

elif selected_page == "Restore Document":

    restore.render()

elif selected_page == "Batch Processing":

    batch.render()

elif selected_page == "OCR Extraction":

    ocr_page.render()

elif selected_page == "AI Assistant":

    ai_page.render()

elif selected_page == "Research Benchmark":

    benchmark.render()

elif selected_page == "About SCARB":

    about.render()


# ==========================================
# 6. FOOTER
# ==========================================

show_footer()