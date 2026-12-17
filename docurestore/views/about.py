
import streamlit as st


# ==========================================================
# PAGE HEADER
# ==========================================================

def show_header():

    st.title("About SCARB")

    st.markdown(
        "Selective Content-Aware Rolling-Ball Correction"
    )

    st.caption(
        "Classical document shadow removal with "
        "selective graphical content protection."
    )

    st.info(
        "DocuRestore helps users improve shadowed document "
        "images, extract readable text and export restored "
        "documents without requiring a trained shadow "
        "removal model."
    )


# ==========================================================
# PROJECT OVERVIEW
# ==========================================================

def show_overview():

    st.subheader("What is DocuRestore?")

    st.write(
        "DocuRestore is a document restoration application "
        "based on the proposed SCARB method. It helps "
        "users restore documents affected by uneven lighting "
        "and unwanted shadows."
    )

    st.write(
        "The system combines classical image processing, "
        "optical character recognition (OCR), document "
        "export and optional AI-assisted document understanding."
    )

    st.write(
        "In Restore Document, users can rotate images, crop "
        "manually or detect and adjust page corners, choose "
        "colour or grayscale output, and adjust restoration "
        "strength. Gentle Lighting offers a separate option "
        "for documents that need less aggressive correction."
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Research Restoration Methods", "4")
    c2.metric("Clean Test Images", "37")
    c3.metric("Evaluated Approaches", "6")
    c4.metric("Graphical Regions", "11")

    st.divider()

    st.subheader("The Problem")

    left, right = st.columns(2)

    with left:

        st.markdown("#### Document Shadows")

        st.write(
            "Documents photographed using smartphones "
            "may contain shadows caused by uneven lighting, "
            "nearby objects or the person taking the picture."
        )

        st.write(
            "These shadows can reduce readability and "
            "interfere with text recognition."
        )

    with right:

        st.markdown("#### Graphical Content Loss")

        st.write(
            "Conventional background correction may treat "
            "dark graphical regions as unwanted shadows."
        )

        st.write(
            "This can unintentionally weaken photographs, "
            "charts and shaded document sections."
        )

    st.success(
        "SCARB addresses this problem by selectively "
        "protecting detected graphical regions during "
        "shadow correction."
    )


# ==========================================================
# ALGORITHM WORKFLOW
# ==========================================================

def show_algorithm():

    st.subheader("How Does SCARB Work?")

    st.write(
        "SCARB combines rolling-ball background correction "
        "with a selective graphical protection mask."
    )

    steps = [
        (
            "01",
            "Document Input",
            "Convert the uploaded document into a grayscale "
            "image for classical image processing."
        ),
        (
            "02",
            "Background Estimation",
            "Estimate uneven document illumination using "
            "the rolling-ball algorithm."
        ),
        (
            "03",
            "Shadow Correction",
            "Correct pixel intensities using the estimated "
            "background illumination."
        ),
        (
            "04",
            "Graphical Content Detection",
            "Detect candidate graphical regions using "
            "Gaussian filtering, Sobel edges and "
            "morphological operations."
        ),
        (
            "05",
            "Selective Filtering",
            "Filter candidate regions according to area, "
            "thickness, aspect ratio and region extent."
        ),
        (
            "06",
            "Soft Protection Mask",
            "Smooth the selected graphical mask using "
            "Gaussian filtering to reduce abrupt transitions."
        ),
        (
            "07",
            "Selective Blending",
            "Blend the original and corrected images "
            "according to the graphical protection mask."
        ),
        (
            "08",
            "Restored Document",
            "Produce the grayscale SCARB result. The application "
            "can optionally transfer the brightness correction to "
            "the original colour image before viewing, downloading "
            "or OCR extraction."
        )
    ]

    for number, title, description in steps:

        with st.container(border=True):

            left, right = st.columns([1, 9])

            with left:

                st.subheader(number)

            with right:

                st.markdown(f"**{title}**")
                st.write(description)

    st.divider()

    st.subheader("Technical Configuration")

    c1, c2, c3 = st.columns(3)

    c1.metric("Rolling-ball Radius", "10 px")
    c2.metric("Minimum Thickness", "30 px")
    c3.metric("Protection Strength", "0.50")

    st.caption(
        "The selected parameters are fixed for the "
        "reported SCARB evaluation. The application's restoration "
        "strength control is separate from the algorithm's fixed "
        "graphical protection strength."
    )

    with st.expander("View Technical Details"):

        st.markdown("#### Background Correction")

        st.latex(
            r"C(x,y)=\operatorname{clip}"
            r"\left(\frac{I(x,y)\times T}"
            r"{\max(B(x,y),1)},0,255\right)"
        )

        st.markdown(
            """
            - **I:** Original grayscale image
            - **B:** Estimated background
            - **T:** 90th percentile of the estimated background
            - **C:** Rolling-ball corrected image
            """
        )

        st.markdown("#### Selective Graphical Protection")

        st.latex(
            r"P(x,y)=\alpha M(x,y)"
        )

        st.latex(
            r"R(x,y)=(1-P(x,y))C(x,y)+P(x,y)I(x,y)"
        )

        st.markdown(
            """
            - **M:** Soft graphical protection mask
            - **Alpha:** Protection strength
            - **P:** Effective protection weight
            - **R:** Final restored image
            """
        )

        st.write(
            "Detected graphical regions receive partial "
            "protection, while other regions primarily "
            "receive standard rolling-ball correction."
        )


# ==========================================================
# RESTORATION METHODS
# ==========================================================

def show_methods():

    st.subheader("Available Restoration Methods")

    methods = [
        {
            "name": "Uniform Brightening",
            "description": (
                "Increases the overall brightness "
                "of the document."
            ),
            "suitable": (
                "Documents that are uniformly dark."
            ),
            "limitation": (
                "Cannot effectively correct complex "
                "local shadows."
            ),
            "parameter": "Brightness factor: 1.10"
        },
        {
            "name": "Rolling-ball R10",
            "description": (
                "Estimates the document background "
                "to correct uneven illumination."
            ),
            "suitable": (
                "General shadow correction and "
                "text-focused restoration."
            ),
            "limitation": (
                "May weaken dark graphical regions."
            ),
            "parameter": "Radius: 10 pixels"
        },
        {
            "name": "Morphological K11",
            "description": (
                "Uses morphological image processing "
                "to estimate and correct the background."
            ),
            "suitable": (
                "General restoration, particularly "
                "when full-image quality is prioritised."
            ),
            "limitation": (
                "May alter the intensity of "
                "graphical content."
            ),
            "parameter": "Kernel size: 11"
        },
        {
            "name": "Proposed SCARB",
            "description": (
                "Combines rolling-ball correction "
                "with selective graphical protection."
            ),
            "suitable": (
                "Documents containing photographs, "
                "charts and shaded sections."
            ),
            "limitation": (
                "Incorrect graphical detection may "
                "preserve unwanted shadows."
            ),
            "parameter": (
                "Radius: 10 | Thickness: 30 | Strength: 0.50"
            )
        }
    ]

    for start in range(0, len(methods), 2):

        columns = st.columns(2)

        for column, method in zip(
            columns,
            methods[start:start + 2]
        ):

            with column:

                with st.container(border=True):

                    st.markdown(
                        f"### {method['name']}"
                    )

                    st.write(method["description"])

                    st.markdown("**Suitable for**")
                    st.write(method["suitable"])

                    st.markdown("**Limitation**")
                    st.write(method["limitation"])

                    st.caption(method["parameter"])

    st.info(
        "No restoration method is guaranteed to perform "
        "best on every document. Users can compare the "
        "available methods and choose the most suitable result."
    )

    st.caption(
        "The four research restoration methods are listed above. "
        "Gentle Lighting and adjustable output settings are "
        "additional application options, not new benchmarked methods."
    )


# ==========================================================
# RESEARCH CONTRIBUTION
# ==========================================================

def show_research():

    st.subheader("Research Contribution")

    st.write(
        "The proposed contribution is a selective "
        "graphical protection mechanism integrated "
        "with classical rolling-ball correction."
    )

    st.write(
        "Unlike standard rolling-ball correction, "
        "SCARB attempts to distinguish graphical "
        "content from regions that primarily require "
        "background illumination correction."
    )

    c1, c2, c3 = st.columns(3)

    with c1:

        st.metric(
            "Full-image RMSE Reduction",
            "7.35%"
        )

        st.caption(
            "Compared with standard rolling-ball "
            "on 37 test images."
        )

    with c2:

        st.metric(
            "Graphical RMSE Reduction",
            "33.27%"
        )

        st.caption(
            "Compared with standard rolling-ball "
            "across six graphical content groups."
        )

    with c3:

        st.metric(
            "Mean OCR Error Reduction",
            "34.98%"
        )

        st.caption(
            "Compared with FSENet "
            "on eight OCR evaluation documents."
        )

    st.divider()

    st.markdown("#### Experimental Evaluation")

    st.markdown(
        """
        The research includes:

        - Full-image restoration evaluation
        - Graphical region preservation
        - OCR character error rate evaluation
        - Ablation studies
        - Dataset degradation severity analysis
        - Synthetic shadow stress testing
        - Comparison with FSENet
        - Visual success and failure case analysis
        """
    )

    st.warning(
        "These findings are specific to the evaluated "
        "samples. Morphological correction achieved "
        "better overall full-image results, while FSENet "
        "achieved better graphical content-group results. "
        "Standard rolling-ball also achieved a slightly lower "
        "mean character error rate than SCARB."
    )

    st.info(
        "The reported benchmark uses the original grayscale "
        "research configurations. Colour output, cropping, "
        "rotation, adjustable restoration strength and Gentle "
        "Lighting are additional application features and are "
        "not included in these reported results."
    )

    st.button(
        "Explore Research Benchmark",
        on_click=navigate,
        args=("Research Benchmark",),
        use_container_width=True,
        key="about_benchmark"
    )


# ==========================================================
# SYSTEM ARCHITECTURE
# ==========================================================

def show_architecture():

    st.subheader("System Architecture")

    st.write(
        "DocuRestore separates document restoration, "
        "text recognition and AI-assisted understanding "
        "into different processing stages. The optional crop "
        "and rotation stage applies to single-document restoration."
    )

    st.graphviz_chart(
        """
        digraph DocuRestore {

            graph [
                rankdir=TB,
                bgcolor="transparent",
                pad=0.3,
                nodesep=0.35,
                ranksep=0.45
            ];

            node [
                shape=box,
                style="rounded,filled",
                fillcolor="#1F2937",
                color="#60A5FA",
                fontcolor="#F3F4F6",
                fontname="Arial",
                fontsize=12,
                margin="0.20,0.15"
            ];

            edge [
                color="#94A3B8",
                arrowsize=0.7
            ];

            user [label="User"];

            input [label="Document Upload"];

            prepare [
                label="Optional Crop / Rotation"
            ];

            restoration [
                label="Classical Restoration Engine"
            ];

            finish [
                label="Output Strength / Colour or Grayscale"
            ];

            output [
                label="Restored Document"
            ];

            export [
                label="Image / PDF Export"
            ];

            ocr [
                label="Tesseract OCR"
            ];

            text [
                label="Extracted and Reviewed Text"
            ];

            ai [
                label="Optional Gemini AI Assistant"
            ];

            response [
                label="Document Understanding"
            ];

            user -> input;
            input -> prepare;
            prepare -> restoration;
            restoration -> finish;
            finish -> output;
            output -> export;
            output -> ocr;
            ocr -> text;
            text -> ai;
            ai -> response;
        }
        """
    )

    st.markdown("#### Technologies Used")

    technologies = [
        ("Python", "Core application development"),
        ("Streamlit", "Web-based user interface"),
        ("NumPy", "Numerical image operations"),
        ("SciPy", "Filtering and region processing"),
        ("scikit-image", "Classical image processing"),
        ("OpenCV", "Image processing utilities"),
        ("Pillow", "Image loading and export"),
        ("Tesseract OCR", "Document text recognition"),
        ("Google Gemini API", "Optional text understanding"),
        ("Pandas", "Experimental data management"),
        ("Altair and Matplotlib", "Research visualisation")
    ]

    for name, purpose in technologies:

        left, right = st.columns([1, 2])

        left.markdown(f"**{name}**")
        right.write(purpose)

    st.info(
        "Gemini is not used to remove shadows or generate "
        "restored images. It is an optional downstream "
        "feature for summarisation, information extraction, "
        "question answering, OCR correction and translation."
    )


# ==========================================================
# LIMITATIONS
# ==========================================================

def show_limitations():

    st.subheader("Current Limitations")

    limitations = [
        (
            "Colour Output",
            "The core research algorithm operates on grayscale "
            "images. Optional colour reconstruction transfers "
            "brightness correction to the original RGB image. "
            "It may change colour intensity or introduce clipping "
            "and does not guarantee exact colour preservation."
        ),
        (
            "Graphical Detection",
            "The detector may incorrectly identify "
            "text, tables or shadows as graphical content."
        ),
        (
            "Severe Shadows",
            "Strong shadows may remain or require a different "
            "restoration method."
        ),
        (
            "Dense Text and Tables",
            "Rolling-ball and SCARB may introduce halos near "
            "dense text, table borders or shaded cells. A lower "
            "restoration strength or another method may look better."
        ),
        (
            "Automatic Cropping",
            "Automatic page detection may miss boundaries or "
            "select the wrong corners. Users should check the "
            "preview and adjust the corners manually. Perspective "
            "correction can also introduce slight resampling blur."
        ),
        (
            "Fixed Parameters",
            "The selected pixel-based parameters may "
            "not be equally suitable for every resolution "
            "or document type."
        ),
        (
            "Evaluation Scope",
            "The experimental findings are based on "
            "selected dataset samples and limited "
            "graphical and OCR evaluation subsets."
        ),
        (
            "OCR Recognition",
            "Extracted text may contain recognition "
            "errors, especially for complex layouts "
            "and unclear documents."
        ),
        (
            "AI Availability and Accuracy",
            "AI features require internet access, "
            "a configured API key and available quota. "
            "Generated responses require manual verification."
        ),
        (
            "Document Privacy",
            "Users should avoid sending confidential "
            "or sensitive document text to external AI services."
        )
    ]

    for title, description in limitations:

        with st.container(border=True):

            st.markdown(f"**{title}**")
            st.write(description)

    st.divider()

    st.subheader("Future Improvements")

    st.markdown(
        """
        - Improved colour preservation and illumination correction
        - Improved graphical region detection
        - Resolution-adaptive restoration parameters
        - Larger real-world document evaluation
        - Improved handling of severe shadows
        - Additional document layout and OCR support
        """
    )


# ==========================================================
# NAVIGATION
# ==========================================================

def navigate(page):

    st.session_state["navigation"] = page


# ==========================================================
# MAIN PAGE
# ==========================================================

def render():

    show_header()

    tabs = st.tabs([
        "Overview",
        "How It Works",
        "Restoration Methods",
        "Research Contribution",
        "System Architecture",
        "Limitations"
    ])

    with tabs[0]:

        show_overview()

    with tabs[1]:

        show_algorithm()

    with tabs[2]:

        show_methods()

    with tabs[3]:

        show_research()

    with tabs[4]:

        show_architecture()

    with tabs[5]:

        show_limitations()

    st.divider()

    left, right = st.columns(2)

    with left:

        st.button(
            "Return to Overview",
            on_click=navigate,
            args=("Overview",),
            use_container_width=True,
            key="about_overview"
        )

    with right:

        st.button(
            "Start Restoring a Document",
            on_click=navigate,
            args=("Restore Document",),
            type="primary",
            use_container_width=True,
            key="about_restore"
        )

    st.caption(
        "DocuRestore | Classical Document Restoration"
    )
