import streamlit as st

import asyncio
asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

import pandas as pd

import joblib
import numpy as np


# Load model
model = joblib.load("churn_model.pkl")

tenure = st.number_input("Tenure (months)", min_value=0)
monthly_charges = st.number_input("Monthly Charges")
total_charges = st.number_input("Total Charges")


contract = st.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])

# Convert contract to numeric (example encoding)
contract_map = {
    "Month-to-month": 0,
    "One year": 1,
    "Two year": 2
}

contract = contract_map[contract]

if st.button("Predict Churn"):
    
    input_data = np.array([[tenure, monthly_charges, total_charges, contract]])
    
    prediction = model.predict(input_data)

    if prediction[0] == 1:
        st.error("⚠️ Customer is likely to CHURN")
    else:
        st.success("✅ Customer is likely to STAY")

st.title("📊 Churn Prediction App")

st.header("Enter Customer Details")

st.title("Bank Customer Churn Dashboard")

# Upload dataset
uploaded_file = st.file_uploader("Upload your dataset", type=["csv"])

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
 
    st.write("Dataset Preview")
    st.write(df.head())

    st.write("Shape of dataset:")
    st.write(df.shape)

    st.write("Columns:")
    st.write(df.columns)
    