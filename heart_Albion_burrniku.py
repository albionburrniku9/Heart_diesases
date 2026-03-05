import streamlit as st
import joblib
import numpy as np
import pandas as pd

st.title("Heart Disease Prediction") #caktojm titullin e aplikacionit

# Load the trained model and scaler
model = joblib.load('best_xgb_model.pkl')
scaler = joblib.load('scaler.pkl')

st.write("Enter the following details to predict the presence of heart disease:")

#These are the input fields for user to enter data and they must match the features used in training
age = st.number_input("Age", min_value=1, max_value=120, value=50)
sex = st.number_input("sex", min_value=0, max_value=1, value=1)
cp = st.number_input("cp", min_value=0, max_value=3, value=0)
trestbps = st.number_input("trestbps", min_value=80, max_value=200, value=120)
chol = st.number_input("chol", min_value=100, max_value=600, value=200)
fbs = st.number_input("fbs", min_value=0, max_value=1, value=0)
restecg = st.number_input("restecg", min_value=0, max_value=2, value=1)
thalach = st.number_input("thalach", min_value=60, max_value=220, value=150)
exang = st.number_input("exang", min_value=0, max_value=1, value=0)
oldpeak = st.number_input("oldpeak", min_value=0.0, max_value=10.0, value=1.0)
slope = st.number_input("slope", min_value=0, max_value=2, value=1)
ca = st.number_input("ca", min_value=0, max_value=4, value=0)
thal = st.number_input("thal", min_value=0, max_value=3, value=2)

#put the inputs into a dataframe in the correct order
input_data = pd.DataFrame({
    'age': age,
    'sex': sex,
    'cp': cp,
    'trestbps': trestbps,
    'chol': chol,
    'fbs': fbs,
    'restecg': restecg,
    'thalach': thalach,
    'exang': exang,
    'oldpeak': oldpeak,
    'slope': slope,
    'ca': ca,
    'thal': thal
}, index=[0])

if st.button("Predict"):
    # Scale the input data
    input_data_scaled = scaler.transform(input_data)

    # Make prediction
    prediction = model.predict(input_data_scaled)

    # Display result
    if prediction[0] == 1:
        st.error("The model predicts that you have heart disease.")
    else:
        st.success("The model predicts that you do not have heart disease.")

# optional: probability output if model supports it
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(input_data_scaled)
        st.write(f"Prediction Probability: No Disease: {proba[0][0]:.2f}, Disease: {proba[0][1]:.2f}")