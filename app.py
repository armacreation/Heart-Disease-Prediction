
import streamlit as st
import pandas as pd
import pickle
import os

# -------------------------------
# Page Config
# -------------------------------
st.set_page_config(page_title="Heart Disease Prediction", page_icon="❤️", layout="centered")

st.title("❤️ Heart Disease Prediction App")
st.write("Ye app trained Machine Learning model use kar ke batata hai ke patient ko heart disease hai ya nahi.")

# -------------------------------
# Load Model & Scaler (agar exist nahi karte to train kar do)
# -------------------------------
if not os.path.exists("model.pkl") or not os.path.exists("scaler.pkl"):
    st.warning("Model files nahi milin. Pehle 'python model.py' run karein taake model train ho.")
    st.stop()

with open("model.pkl", "rb") as f:
    model = pickle.load(f)

with open("scaler.pkl", "rb") as f:
    scaler = pickle.load(f)

st.success("✅ Trained model load ho gaya hai!")

st.divider()

# -------------------------------
# User Input Form
# -------------------------------
st.header("🩺 Enter Patient Details")

col1, col2 = st.columns(2)

with col1:
    age = st.number_input("Age", min_value=1, max_value=120, value=50)
    sex = st.selectbox("Sex", options=[("Male", 1), ("Female", 0)], format_func=lambda x: x[0])[1]
    cp = st.selectbox("Chest Pain Type (cp)", options=[0, 1, 2, 3])
    trestbps = st.number_input("Resting Blood Pressure (trestbps)", value=120)
    chol = st.number_input("Cholesterol (chol)", value=200)
    fbs = st.selectbox("Fasting Blood Sugar > 120 mg/dl (fbs)", options=[("No", 0), ("Yes", 1)], format_func=lambda x: x[0])[1]
    restecg = st.selectbox("Resting ECG (restecg)", options=[0, 1, 2])

with col2:
    thalach = st.number_input("Max Heart Rate Achieved (thalach)", value=150)
    exang = st.selectbox("Exercise Induced Angina (exang)", options=[("No", 0), ("Yes", 1)], format_func=lambda x: x[0])[1]
    oldpeak = st.number_input("Oldpeak (ST depression)", value=1.0, step=0.1)
    slope = st.selectbox("Slope", options=[0, 1, 2])
    ca = st.selectbox("Number of Major Vessels (ca)", options=[0, 1, 2, 3, 4])
    thal = st.selectbox("Thal", options=[0, 1, 2, 3])

# -------------------------------
# Prediction
# -------------------------------
if st.button("🔍 Predict"):
    input_data = pd.DataFrame([{
        "age": age,
        "sex": sex,
        "cp": cp,
        "trestbps": trestbps,
        "chol": chol,
        "fbs": fbs,
        "restecg": restecg,
        "thalach": thalach,
        "exang": exang,
        "oldpeak": oldpeak,
        "slope": slope,
        "ca": ca,
        "thal": thal
    }])

    input_scaled = scaler.transform(input_data)
    prediction = model.predict(input_scaled)[0]
    probability = model.predict_proba(input_scaled)[0][1]

    st.divider()
    if prediction == 1:
        st.error(f"⚠️ High chance of Heart Disease. (Probability: {probability*100:.2f}%)")
    else:
        st.success(f"✅ Low chance of Heart Disease. (Probability: {probability*100:.2f}%)")

    st.caption("Note: Ye sirf ek demo/educational model hai, medical diagnosis ke liye doctor se consult karein.")