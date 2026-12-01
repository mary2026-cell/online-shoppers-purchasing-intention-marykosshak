import streamlit as st
import pandas as pd
import numpy as np
import joblib


# Set page title
st.set_page_config(page_title="Customer Purchase Intention Predictor", layout="centered")

st.title("🛍️ Customer Purchase Intention Predictor")
st.write("This application predicts whether an online shopper is likely to complete a purchase based on their browsing behavior metrics.")

# Load the best pre-trained model pipeline
@st.cache_resource
def load_model():
    return joblib.load('best_customer_purchase_model_v1.pkl')

model = load_model()

# Create interactive input controls based on dataset features
st.header("User Session Metrics")

col1, col2 = st.columns(2)

with col1:
    administrative = st.number_input("Administrative Pages Visited", min_value=0, max_value=30, value=2, step=1)
    administrative_duration = st.number_input("Duration on Admin Pages (seconds)", min_value=0.0, value=40.0, step=10.0)
    informational = st.number_input("Informational Pages Visited", min_value=0, max_value=30, value=0, step=1)
    informational_duration = st.number_input("Duration on Informational Pages (seconds)", min_value=0.0, value=0.0, step=10.0)
    product_related = st.number_input("Product Related Pages Visited", min_value=0, max_value=800, value=15, step=1)
    product_related_duration = st.number_input("Duration on Product Related Pages (seconds)", min_value=0.0, value=350.0, step=50.0)

with col2:
    bounce_rates = st.slider("Bounce Rate", min_value=0.0, max_value=0.2, value=0.02, step=0.01)
    exit_rates = st.slider("Exit Rate", min_value=0.0, max_value=0.2, value=0.04, step=0.01)
    page_values = st.number_input("Page Values (Average page value prior to checkout)", min_value=0.0, value=6.0, step=1.0)
    special_day = st.slider("Closeness to a Special Day (e.g., Mother's Day)", min_value=0.0, max_value=1.0, value=0.0, step=0.1)
    operating_systems = st.selectbox("Operating System Code", options=[1, 2, 3, 4, 5, 6, 7, 8], index=1)
    browser = st.selectbox("Browser Code", options=[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13], index=1)

col3, col4 = st.columns(2)

with col3:
    region = st.selectbox("Region Code", options=[1, 2, 3, 4, 5, 6, 7, 8, 9], index=0)
    traffic_type = st.selectbox("Traffic Type Code", options=list(range(1, 21)), index=1)
    month = st.selectbox("Month", options=['Jan', 'Feb', 'Mar', 'May', 'June', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'], index=9)

with col4:
    visitor_type = st.selectbox("Visitor Type", options=['Returning_Visitor', 'New_Visitor', 'Other'], index=0)
    weekend = st.selectbox("Weekend Session?", options=[True, False], index=1)

# Structure the input row into a pandas DataFrame matching pipeline expectancies
input_data = pd.DataFrame([{
    'Administrative': administrative,
    'Administrative_Duration': administrative_duration,
    'Informational': informational,
    'Informational_Duration': informational_duration,
    'ProductRelated': product_related,
    'ProductRelated_Duration': product_related_duration,
    'BounceRates': bounce_rates,
    'ExitRates': exit_rates,
    'PageValues': page_values,
    'SpecialDay': special_day,
    'Month': month,
    'OperatingSystems': operating_systems,
    'Browser': browser,
    'Region': region,
    'TrafficType': traffic_type,
    'VisitorType': visitor_type,
    'Weekend': weekend
}])

# Make prediction
if st.button("Predict Purchase Intention"):
    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0][1]

    st.subheader("Prediction Results:")
    if prediction:
        st.success(f"🎯 **Prediction: Transaction Likely!** (Probability of purchase: {probability * 100:.2f}%)")
    else:
        st.warning(f"📉 **Prediction: No Transaction Likely.** (Probability of purchase: {probability * 100:.2f}%)")
