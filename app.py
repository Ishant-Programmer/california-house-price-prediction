import streamlit as st
import pandas as pd
import joblib
import os
import subprocess
import sys

st.set_page_config(
    page_title="California House Price Prediction",
    page_icon="🏠",
    layout="wide"
)

st.title("🏠 California House Price Prediction")
st.write("Enter the details of a house/block below to predict its median house value.")

# Train the model automatically if it doesn't exist
if (
    not os.path.exists("models/preprocessor.pkl")
    or not os.path.exists("models/housing_price_model.pkl")
):
    with st.spinner("Training model for first deployment... Please wait."):
        subprocess.run([sys.executable, "train.py"], check=True)

# Load the saved preprocessing pipeline
preprocessor=joblib.load("models/preprocessor.pkl")

# Load the trained RandomForest model
model=joblib.load("models/housing_price_model.pkl")

st.subheader("📍 Location")
col1,col2=st.columns(2)

# Longitude of the block
with col1:
    longitude=st.number_input(
        "Longitude",
        min_value=-124.35,
        max_value=-114.31,
        value=-119.57
    )

# Latitude of the block
with col2:
    latitude=st.number_input(
        "Latitude",
        min_value=32.54,
        max_value=41.95,
        value=35.63
    )

# Category of how close the block is to the ocean
ocean_proximity=st.selectbox(
    "Ocean Proximity",
    ["NEAR BAY","<1H OCEAN","INLAND","NEAR OCEAN","ISLAND"]
)

st.subheader("🏘️ Housing Details")
col1,col2=st.columns(2)

# Median age of houses in the block
with col1:
    housing_median_age=st.number_input(
        "Housing Median Age",
        min_value=1,
        max_value=100,
        value=25
    )

# Total number of rooms in the block
with col2:
    total_rooms=st.number_input(
        "Total Rooms",
        min_value=1,
        value=2000
    )

# Total number of bedrooms in the block
with col1:
    total_bedrooms=st.number_input(
        "Total Bedrooms",
        min_value=1,
        value=400
    )

# Total population in the block
with col2:
    population=st.number_input(
        "Population",
        min_value=1,
        value=1000
    )

st.subheader("💰 Household Info")
col1,col2=st.columns(2)

# Number of households in the block
with col1:
    households=st.number_input(
        "Households",
        min_value=1,
        value=400
    )

# Median income of households in the block (in tens of thousands of dollars)
with col2:
    median_income=st.number_input(
        "Median Income (in $10,000s)",
        min_value=0.0,
        value=3.5
    )

# Create a dataframe from the user inputs
input_data=pd.DataFrame({
    "longitude":[longitude],
    "latitude":[latitude],
    "housing_median_age":[housing_median_age],
    "total_rooms":[total_rooms],
    "total_bedrooms":[total_bedrooms],
    "population":[population],
    "households":[households],
    "median_income":[median_income],
    "ocean_proximity":[ocean_proximity]
})

# Predict the median house value
if st.button("Predict Price"):

    # Apply the preprocessing pipeline
    processed_data=preprocessor.transform(input_data)

    # Predict the price
    prediction=model.predict(processed_data)
    predicted_price=prediction[0]

    # Display prediction result
    st.markdown(f"### 🎯 Predicted Median House Value: ${predicted_price:,.2f}")

    # Input Summary
    st.markdown("## 📋 Input Summary")
    summary={
        "Longitude":longitude,
        "Latitude":latitude,
        "Ocean Proximity":ocean_proximity,
        "Housing Median Age":housing_median_age,
        "Total Rooms":total_rooms,
        "Total Bedrooms":total_bedrooms,
        "Population":population,
        "Households":households,
        "Median Income":median_income
    }
    st.table(summary)

    # Price Segment
    st.markdown("## 🏷️ Price Segment")
    if predicted_price<150000:
        st.info("🟢 BUDGET SEGMENT")
    elif predicted_price<350000:
        st.warning("🟡 MID-RANGE SEGMENT")
    else:
        st.error("🔴 PREMIUM SEGMENT")
