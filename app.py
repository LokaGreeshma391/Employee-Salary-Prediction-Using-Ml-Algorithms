from pyngrok import ngrok
import os
import streamlit as st
import pandas as pd
import joblib

# Load the trained model
model = joblib.load("best_model.pkl")

st.set_page_config(page_title="Employee Salary Classification", page_icon="💼", layout="centered")

st.title("💼 Employee Salary Classification App")
st.markdown("Predict whether an employee earns >50K or ≤50K based on input features.")

# Sidebar inputs
st.sidebar.header("Input Employee Details")

# Input features
age = st.sidebar.slider("Age", 18, 65, 30)

workclass_levels = {
    "Private": 0,
    "Self-emp-not-inc": 1,
    "Local-gov": 2,
    "Others": 3,
    "State-gov": 4,
    "Self-emp-inc": 5,
    "Federal-gov": 6
}

workclass = st.sidebar.selectbox("Workclass", list(workclass_levels.keys()))
workclass_num = workclass_levels[workclass]

fnlwgt = st.sidebar.number_input("Final Weight (fnlwgt)", min_value=1, max_value=1000000, value=100000)

# Education levels and numeric mapping
education_levels = {
    "Preschool": 1,
    "1st-4th": 2,
    "5th-6th": 3,
    "7th-8th": 4,
    "9th": 5,
    "10th": 6,
    "11th": 7,
    "12th": 8,
    "HS-grad": 9,
    "Some-college": 10,
    "Assoc-voc": 11,
    "Assoc-acdm": 12,
    "Bachelors": 13,
    "Masters": 14,
    "Prof-school": 15,
    "Doctorate": 16
}

education = st.sidebar.selectbox("Education Level", list(education_levels.keys()))
education_num = education_levels[education]

# Occupation mapping
occupation_levels = {
    "Tech-support": 0,
    "Craft-repair": 1,
    "Other-service": 2,
    "Sales": 3,
    "Exec-managerial": 4,
    "Prof-specialty": 5,
    "Handlers-cleaners": 6,
    "Machine-op-inspct": 7,
    "Adm-clerical": 8,
    "Farming-fishing": 9,
    "Transport-moving": 10,
    "Priv-house-serv": 11,
    "Protective-serv": 12,
    "Armed-Forces": 13
}

occupation = st.sidebar.selectbox("Job Role", list(occupation_levels.keys()))
occupation_num = occupation_levels[occupation]


gender_options = {
    'Male': 1,
    'Female': 0
}
gender = st.sidebar.selectbox("Gender", list(gender_options.keys()))
gender_num = gender_options[gender]

marital_status_options = {
    'Married-civ-spouse': 2,
    'Married-AF-spouse': 4,
    'Never-married': 0,
    'Separated': 5,
    'Divorced': 6,
    'Widowed': 3,
    'Married-spouse-absent': 1
}

marital_status = st.sidebar.selectbox("Marital Status", list(marital_status_options.keys()))
marital_status_num = marital_status_options[marital_status]

capital_gain = st.sidebar.number_input("Capital Gain", min_value=0)
capital_loss = st.sidebar.number_input("Capital Loss", min_value=0)

hours_per_week = st.sidebar.slider("Hours per week", 1, 80, 40)
experience = st.sidebar.slider("Years of Experience", 0, 40, 5)


# Input DataFrame
input_df = pd.DataFrame({
    'age': [age],
    'workclass_num': [workclass_num],
    'fnlwgt': [fnlwgt],
    'education_num': [education_num],
    'occupation_num': [occupation_num],
    'gender': [gender_num],
    'marital-status': [marital_status_num],
    'capital-gain': [capital_gain],
    'capital-loss': [capital_loss],
    'hours-per-week': [hours_per_week],
    'experience': [experience],
})


st.write("### 🔎 Input Data")
st.write(input_df)

# Predict button
if st.button("Predict Salary Class"):
    prediction = model.predict(input_df)
    st.success(f"✅ Prediction: {prediction[0]}")

# Batch prediction
st.markdown("---")
st.markdown("#### 📂 Batch Prediction")
uploaded_file = st.file_uploader("Upload a CSV file for batch prediction", type="csv")

if uploaded_file is not None:
    batch_data = pd.read_csv(uploaded_file)
    st.write("Uploaded data preview:", batch_data.head())
    batch_preds = model.predict(batch_data)
    batch_data['PredictedClass'] = batch_preds
    st.write("✅ Predictions:")
    st.write(batch_data.head())
    csv = batch_data.to_csv(index=False).encode('utf-8')
    st.download_button("Download Predictions CSV", csv, file_name='predicted_classes.csv', mime='text/csv')
