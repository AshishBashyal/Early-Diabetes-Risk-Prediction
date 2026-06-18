import streamlit as st
import pandas as pd
import pickle
import numpy as np

# Load the trained model
# Using Logistic Regression as it provides predict_proba for "how diabetic" risk percentage
MODEL_PATH = "models/logistic_regression_model.pkl"

@st.cache_resource
def load_model():
    with open(MODEL_PATH, "rb") as f:
        return pickle.load(f)

model = load_model()

def main():
    st.set_page_config(page_title="Early Diabetes Risk Prediction", page_icon="🩸", layout="centered")
    
    st.title("🩸 Early Diabetes Risk Prediction")
    st.write("""
    This application predicts the risk of early-stage diabetes based on your health information.
    Please fill in the details below to see your risk assessment.
    """)
    
    st.header("Patient Information")
    
    # Create columns for better layout
    col1, col2 = st.columns(2)
    
    with col1:
        age = st.number_input("Age (years)", min_value=1, max_value=120, value=30, step=1)
        gender = st.selectbox("Biological Sex", ["Female", "Male"])
        # Pregnancies is only applicable for females
        if gender == "Female":
            pregnancies = st.number_input("Number of Pregnancies", min_value=0, max_value=20, value=0, step=1)
        else:
            pregnancies = 0
            
        glucose = st.number_input("Glucose Level (mg/dL)", min_value=0.0, max_value=300.0, value=100.0, step=1.0, help="Fasting blood sugar level")
        blood_pressure = st.number_input("Blood Pressure (mm Hg)", min_value=0.0, max_value=200.0, value=70.0, step=1.0, help="Diastolic blood pressure")
        
    with col2:
        height = st.number_input("Height (cm)", min_value=50.0, max_value=300.0, value=170.0, step=1.0)
        weight = st.number_input("Weight (kg)", min_value=10.0, max_value=300.0, value=70.0, step=1.0)
        
        # Calculate BMI
        height_m = height / 100
        bmi = weight / (height_m ** 2)
        st.info(f"Calculated BMI: {bmi:.2f}")
        
        skin_thickness = st.number_input("Skin Thickness (mm)", min_value=0.0, max_value=100.0, value=20.0, step=1.0, help="Triceps skin fold thickness")
        insulin = st.number_input("Insulin (IU/mL)", min_value=0.0, max_value=1000.0, value=79.0, step=1.0, help="2-Hour serum insulin")
        dpf = st.number_input("Diabetes Pedigree Function", min_value=0.0, max_value=3.0, value=0.5, step=0.01, help="A function which scores likelihood of diabetes based on family history")
        
    st.markdown("---")
    
    # Predict button
    if st.button("Predict Diabetes Risk", type="primary"):
        # Create input array matching the model's expected features
        # Features: Pregnancies, Glucose, BloodPressure, SkinThickness, Insulin, BMI, DiabetesPedigreeFunction, Age
        
        input_data = pd.DataFrame([[
            pregnancies,
            glucose,
            blood_pressure,
            skin_thickness,
            insulin,
            bmi,
            dpf,
            age
        ]], columns=["Pregnancies", "Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI", "DiabetesPedigreeFunction", "Age"])
        
        # Make prediction
        prediction = model.predict(input_data)[0]
        prediction_proba = model.predict_proba(input_data)[0]
        
        risk_percentage = prediction_proba[1] * 100
        
        st.header("Results")
        
        if prediction == 1:
            st.error(f"**High Risk of Diabetes**")
            st.write("Based on the provided information, the model indicates a high risk for diabetes.")
        else:
            st.success(f"**Low Risk of Diabetes**")
            st.write("Based on the provided information, the model indicates a low risk for diabetes.")
            
        st.subheader("How diabetic are they? (Risk Probability)")
        
        # Progress bar for visual risk representation
        st.progress(int(risk_percentage))
        st.write(f"**Risk Level: {risk_percentage:.2f}%**")
        
        if risk_percentage < 30:
            st.info("The patient is currently in the low-risk zone. Maintaining a healthy lifestyle is recommended.")
        elif risk_percentage < 70:
            st.warning("The patient is in a moderate-risk zone. It may be wise to consult a healthcare professional for a checkup.")
        else:
            st.error("The patient is in a high-risk zone. Immediate consultation with a healthcare provider is strongly advised.")

if __name__ == "__main__":
    main()
