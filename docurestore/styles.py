
import streamlit as st


def apply_styles():

    st.markdown("""
    <style>

    .block-container {
        max-width: 1450px;
        padding-top: 3.5rem;
        padding-bottom: 2rem;
    }

    .brand-title {
        font-size: 38px;
        font-weight: 800;
        color: #52745A;
        margin-bottom: 0;
    }

    .brand-subtitle {
        font-size: 15px;
        color: #526B56;
        margin-bottom: 8px;
    }

    .hero-section {
        background: linear-gradient(
            120deg,
            #DCE7DB,
            #E7EFE3,
            #F1F5EF
        );
        border: 1px solid #CEDDCC;
        border-radius: 18px;
        padding: 35px;
        margin-bottom: 25px;
    }

    .hero-title {
        font-size: 42px;
        font-weight: 800;
        color: #304B36;
        margin-bottom: 10px;
    }

    .hero-description {
        font-size: 17px;
        color: #405A46;
        line-height: 1.7;
        max-width: 850px;
    }

    .feature-card {
        background: #FFFFFF;
        border: 1px solid #CEDDCC;
        border-radius: 14px;
        padding: 22px;
        min-height: 230px;
        box-sizing: border-box;
        margin-bottom: 15px;
    }

    .feature-icon {
        font-size: 30px;
        margin-bottom: 12px;
    }

    .feature-title {
        font-size: 19px;
        font-weight: 700;
        color: #304B36;
        margin-bottom: 8px;
    }

    .feature-description {
        font-size: 14px;
        color: #405A46;
        line-height: 1.6;
    }

    div[data-testid="stMetric"] {
        background: #FFFFFF;
        border: 1px solid #CEDDCC;
        border-radius: 12px;
        padding: 18px;
    }

    .stButton > button {
        width: 100%;
        min-height: 45px;
        border-radius: 9px;
        font-weight: 600;
    }

    .stDownloadButton > button {
        border-radius: 9px;
        font-weight: 600;
    }

    section[data-testid="stSidebar"] {
        border-right: 1px solid #CEDDCC;
    }

    section[data-testid="stSidebar"] .stButton > button {
        justify-content: flex-start;
        text-align: left;
        min-height: 38px;
    }

    .footer-text {
        text-align: center;
        color: #526B56;
        font-size: 13px;
        padding: 15px;
    }

    </style>
    """, unsafe_allow_html=True)



def feature_card(icon, title, description):

    st.html(
        f"""
        <div class="feature-card">
            <div class="feature-icon">{icon}</div>
            <div class="feature-title">{title}</div>
            <div class="feature-description">
                {description}
            </div>
        </div>
        """
    )




def show_footer():

    st.divider()

    st.html("""
        <div class="footer-text">
            DocuRestore | CSC649 Group Project
            <br>
            Classical Image Processing and
            Document Intelligence
        </div>
    """)

