import streamlit as st
import pandas as pd
import numpy as np
import joblib

# Set page configuration
st.set_page_config(
    page_title="Stroke Prediction App",
    page_icon="🧠",
    layout="wide"
)

# Custom CSS for styling
st.markdown("""
<style>
    .main {
        background-color: #f8f9fa;
        font-family: 'Inter', sans-serif;
    }
    h1 {
        color: #2c3e50;
        text-align: center;
        font-weight: 800;
        margin-bottom: 20px;
    }
    .stButton>button {
        background-color: #e74c3c;
        color: white;
        border-radius: 8px;
        font-size: 18px;
        font-weight: 600;
        padding: 10px 24px;
        border: none;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        transition: all 0.3s ease;
        width: 100%;
    }
    .stButton>button:hover {
        background-color: #c0392b;
        transform: translateY(-2px);
    }
    .stMetric {
        background-color: white;
        padding: 15px;
        border-radius: 10px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.05);
    }
    [data-testid="stMetricLabel"], [data-testid="stMetricValue"] {
        color: #000000 !important;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_model():
    try:
        model = joblib.load('stroke_pipeline.pkl')
        return model
    except FileNotFoundError:
        return None

def main():
    st.title("🧠 Stroke Risk Predictor")
    st.markdown("<p style='text-align: center; color: #7f8c8d; font-size: 18px;'>Enter your health details below to predict your estimated risk of a stroke.</p>", unsafe_allow_html=True)
    st.markdown("---")

    model = load_model()
    
    if model is None:
        st.error("Model not found! Please run the Jupyter Notebook first to generate `stroke_pipeline.pkl`.")
        return

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Personal Details")
        age = st.slider("Age (years)", 0, 100, 45)
        gender = st.selectbox("Gender", ["Male", "Female"])
        ever_married = st.selectbox("Ever Married?", ["No", "Yes"])
        work_type = st.selectbox("Work Type", ["Private", "Self-employed", "Govt_job", "children", "Never_worked"])
        residence_type = st.selectbox("Residence Type", ["Urban", "Rural"])

    with col2:
        st.subheader("Health Metrics")
        bmi = st.number_input("Body Mass Index (BMI)", min_value=10.0, max_value=80.0, value=25.0, step=0.1)
        avg_glucose_level = st.number_input("Average Glucose Level", min_value=40.0, max_value=300.0, value=100.0, step=1.0)
        hypertension = st.selectbox("Do you have Hypertension?", ["No", "Yes"])
        heart_disease = st.selectbox("Do you have Heart Disease?", ["No", "Yes"])
        smoking_status = st.selectbox("Smoking Status", ["never smoked", "formerly smoked", "smokes", "Unknown"])

    st.markdown("---")
    
    # Predict button
    if st.button("Predict Stroke Risk"):
        with st.spinner('Analyzing risk...'):
            # Prepare data
            input_data = pd.DataFrame({
                'gender': [gender],
                'age': [age],
                'hypertension': [1 if hypertension == "Yes" else 0],
                'heart_disease': [1 if heart_disease == "Yes" else 0],
                'ever_married': [ever_married],
                'work_type': [work_type],
                'Residence_type': [residence_type],
                'avg_glucose_level': [avg_glucose_level],
                'bmi': [bmi],
                'smoking_status': [smoking_status]
            })

            # Get prediction
            prediction = model.predict(input_data)[0]
            probability = model.predict_proba(input_data)[0][1]

            st.markdown("### Results")
            res_col1, res_col2 = st.columns(2)
            
            with res_col1:
                st.metric(label="Stroke Probability", value=f"{probability * 100:.1f}%")
            
            with res_col2:
                if prediction == 1:
                    st.error("⚠️ **High Risk of Stroke Detected.** Please consult a healthcare professional immediately.")
                else:
                    st.success("✅ **Low Risk of Stroke.** Keep up the healthy lifestyle!")
            
            st.progress(probability)

if __name__ == "__main__":
    main()
