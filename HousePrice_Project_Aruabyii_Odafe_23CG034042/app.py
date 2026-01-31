import streamlit as st
import joblib
import pandas as pd
import numpy as np

# 1. Load the saved model
@st.cache_resource # Keeps the model in memory for speed
def load_model():
    return joblib.load('model/house_price_model.pkl')

model = load_model()

# 2. Web GUI Layout
st.set_page_config(page_title="House Price Predictor", layout="centered")

st.title("🏠 House Price Prediction System")
st.write("Enter the details below to estimate the market value of the house.")

st.divider()

# 3. Input Fields for the 6 Selected Features
col1, col2 = st.columns(2)

with col1:
    overall_qual = st.slider("Overall Quality (1-10)", 1, 10, 5)
    gr_liv_area = st.number_input("Above Ground Living Area (SqFt)", min_value=300, max_value=6000, value=1500)
    total_bsmt_sf = st.number_input("Total Basement Area (SqFt)", min_value=0, max_value=6000, value=1000)

with col2:
    garage_cars = st.selectbox("Garage Capacity (Cars)", [0, 1, 2, 3, 4, 5])
    full_bath = st.selectbox("Full Bathrooms", [1, 2, 3, 4])
    year_built = st.number_input("Year Built", min_value=1870, max_value=2026, value=2000)

# 4. Prediction Logic
if st.button("Predict House Price"):
    # Arrange inputs into the format the model expects
    input_data = pd.DataFrame([[
        overall_qual, gr_liv_area, total_bsmt_sf, garage_cars, full_bath, year_built
    ]], columns=['OverallQual', 'GrLivArea', 'TotalBsmtSF', 'GarageCars', 'FullBath', 'YearBuilt'])
    
    prediction = model.predict(input_data)[0]
    
    st.success(f"### Estimated Price: ${prediction:,.2f}")