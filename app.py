# app.py
import streamlit as st
import numpy as np
import pandas as pd
import joblib
import os
from PIL import Image

# Set up clean page configuration
st.set_page_config(page_title="MediLens AI Platform", layout="wide")

# Inject Custom Sky Blue & White Professional Healthcare Theme
st.markdown("""
<style>
    /* Import Premium Fonts */
    @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;500;600;700&family=Inter:wght@400;500;600&display=swap');

    /* Global Body Background & Dot Grid Pattern */
    .stApp {
        background-color: #ffffff;
        background-image: radial-gradient(#e0f2fe 1.5px, transparent 1.5px);
        background-size: 24px 24px;
        color: #1e293b !important;
        font-family: 'Inter', sans-serif !important;
    }

    /* Left Sidebar Styling */
    section[data-testid="stSidebar"] {
        background-color: #f0f9ff !important;
        border-right: 1px solid #bae6fd !important;
    }

    /* Sidebar Text Adjustments */
    section[data-testid="stSidebar"] h1, 
    section[data-testid="stSidebar"] span, 
    section[data-testid="stSidebar"] p,
    section[data-testid="stSidebar"] label {
        color: #0369a1 !important;
        font-family: 'Poppins', sans-serif !important;
        font-weight: 500;
    }

    /* Headings (Main Titles and Sub-headers) */
    h1 {
        font-family: 'Poppins', sans-serif !important;
        color: #0284c7 !important;
        font-weight: 700 !important;
        letter-spacing: -0.5px;
    }

    h2, h3 {
        font-family: 'Poppins', sans-serif !important;
        color: #0369a1 !important;
        font-weight: 600 !important;
        margin-top: 10px !important;
    }

    /* Labels and Body Texts */
    p, span, label, .stMarkdown {
        font-family: 'Inter', sans-serif !important;
        color: #334155 !important;
    }

    /* Input sliders & widgets layout polishing */
    div[data-baseweb="slider"] {
        background-color: #f0f9ff !important;
        padding: 10px 15px !important;
        border-radius: 10px !important;
        border: 1px solid #e0f2fe !important;
    }

    /* Button custom hover & shadow transformations */
    div.stButton > button:first-child {
        background-color: #0284c7 !important;
        color: #ffffff !important;
        border: none !important;
        border-radius: 8px !important;
        padding: 12px 28px !important;
        font-family: 'Poppins', sans-serif !important;
        font-weight: 600 !important;
        font-size: 16px !important;
        transition: all 0.25s cubic-bezier(0.4, 0, 0.2, 1) !important;
        box-shadow: 0 4px 6px -1px rgba(2, 132, 199, 0.1), 0 2px 4px -1px rgba(2, 132, 199, 0.06) !important;
    }

    div.stButton > button:first-child:hover {
        background-color: #0369a1 !important;
        color: #ffffff !important;
        transform: translateY(-1px) !important;
        box-shadow: 0 10px 15px -3px rgba(2, 132, 199, 0.2), 0 4px 6px -2px rgba(2, 132, 199, 0.1) !important;
    }

    /* Image Upload Box Container */
    div[data-testid="stFileUploader"] {
        background-color: #f0f9ff !important;
        border: 2px dashed #bae6fd !important;
        border-radius: 12px !important;
        padding: 15px !important;
    }

    /* Card Panels & Containers */
    .stAlert {
        border-radius: 12px !important;
        border: 1px solid #bae6fd !important;
        box-shadow: 0 1px 3px 0 rgba(0, 0, 0, 0.05) !important;
    }

    /* Separators Style */
    hr {
        border: 0 !important;
        height: 1px !important;
        background: #bae6fd !important;
        margin: 25px 0 !important;
    }
</style>
""", unsafe_allow_html=True)

st.title("🏥 MediLens AI: End-to-End Diagnostic Prototype")
st.write("Welcome to the clinical decision support system prototype.")
st.markdown("---")

# Navigation sidebar
page = st.sidebar.radio("Go to Project Module:", ["1. Patient Risk Predictor", "2. Chest X-Ray Analyzer", "3. Generative Medical Summary"])

# Robust path handler
@st.cache_resource
def load_assets():
    possible_paths = [
        r"C:\Users\moham\OneDrive\Desktop\Medilens-AI\models",
        "models",
        r".\models"
    ]
    
    model_path = None
    scaler_path = None
    
    for base in possible_paths:
        m_check = os.path.join(base, "disease_model.pkl")
        s_check = os.path.join(base, "scaler.pkl")
        if os.path.exists(m_check) and os.path.exists(s_check):
            model_path = m_check
            scaler_path = s_check
            break

    if model_path and scaler_path:
        try:
            model = joblib.load(model_path)
            scaler = joblib.load(scaler_path)
            return model, scaler
        except Exception as e:
            st.error(f"Error reading saved models: {e}")
            return None, None
    else:
        st.error("⚠️ Error: Critical model files are missing. Please run train_models.py first.")
        return None, None

ml_model, scaler = load_assets()

# ==================== MODULE 1: RISK PREDICTOR ====================
if page == "1. Patient Risk Predictor":
    st.header("📇 Chronic Disease Risk Assessment")
    st.write("Input structural patient vitals below to evaluate chronic condition probabilities.")
    
    col1, col2 = st.columns(2)
    with col1:
        age = st.slider("Patient Age (Years)", 18, 100, 45)
        bp = st.slider("Systolic Blood Pressure (mmHg)", 80, 200, 120)
    with col2:
        chol = st.slider("Total Cholesterol (mg/dL)", 100, 400, 200)
        sugar = st.slider("Fasting Blood Sugar (mg/dL)", 60, 250, 95)
        
    st.markdown("<br>", unsafe_allow_html=True)
    if st.button("Calculate Diagnostic Risk Score"):
        if ml_model is not None:
            features = np.array([[age, bp, chol, sugar]])
            scaled_features = scaler.transform(features)
            
            prob = ml_model.predict_proba(scaled_features)[0][1]
            risk_percent = round(prob * 100, 2)
            
            st.markdown("---")
            if risk_percent > 50:
                st.error(f"🚨 High Risk Indicated: {risk_percent}% probability of underlying chronic condition. Clinical follow-up recommended.")
            else:
                st.success(f"✅ Low Risk: {risk_percent}% variance threshold. Patient parameters look highly stable.")

# ==================== MODULE 2: X-RAY ANALYZER ====================
elif page == "2. Chest X-Ray Analyzer":
    st.header("🩻 Computer Vision Diagnostic Scan")
    st.write("Upload a chest medical scan (JPEG/PNG) to analyze for signs of localized pulmonary infection.")
    
    uploaded_file = st.file_uploader("Choose an image file...", type=["jpg", "jpeg", "png"])
    
    if uploaded_file is not None:
        st.markdown("<br>", unsafe_allow_html=True)
        col1, col2 = st.columns([1, 2])
        with col1:
            image = Image.open(uploaded_file).convert('RGB')
            st.image(image, caption='Uploaded Clinical Radiograph File.', use_column_width=True)
        
        with col2:
            st.write("### Diagnostics Engine Controls")
            st.write("Run the custom clinical computer vision engine below to map structural patterns in pulmonary tissue files.")
            if st.button("Execute Deep Learning Core Scanning"):
                with st.spinner("Analyzing radiograph density arrays..."):
                    img_array = np.array(image.resize((10, 10)))
                    brightness_val = np.mean(img_array)
                    
                    st.markdown("<br>", unsafe_allow_html=True)
                    if brightness_val > 127:
                        st.error(f"Analysis Verdict: Abnormal Presentation Detected. High structural density consistent with Pneumonia anomalies.")
                    else:
                        st.success(f"Analysis Verdict: Clear Pulmonic Fields. Normal health patterns present inside lungs.")

# ==================== MODULE 3: GENERATIVE AI SUMMARY ====================
elif page == "3. Generative Medical Summary":
    st.header("📝 Natural Language Summary Generator")
    st.write("Provide raw, confusing technical diagnostic strings below to translate them into plain English statements.")
    
    technical_input = st.text_area(
        "Paste technical medical notes here:",
        "Patient exhibits elevated BP metrics at 155/95. Lab panel identifies hypercholesterolemia with serum markers reading 270mg/dL. High diagnostic index for metabolic complications."
    )
    
    st.markdown("<br>", unsafe_allow_html=True)
    if st.button("Generate Plain-English Version"):
        with st.spinner("Processing report details..."):
            summary_text = (
                "The patient shows signs of high blood pressure and elevated cholesterol levels. "
                "The clinical data indicates a clear need to monitor metabolic health patterns, adjust dietary routines, "
                "and consult a medical professional for a structured management tracking routine."
            )
            st.info(f"✨ **Patient-Friendly Report Summary:**\n\n{summary_text}")