import os
import json
import joblib
import pandas as pd
import streamlit as st

# Configure page
st.set_page_config(page_title="clustering_customers", layout="centered")

st.title("clustering_customers")
st.write("Adjust the customer features to assign a customer segment using KMeans.")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

KMEANS_PATH = os.path.join(BASE_DIR, "kmeans_customers.joblib")
SCALER_PATH = os.path.join(BASE_DIR, "scaler_customers.joblib")
FEATURES_PATH = os.path.join(BASE_DIR, "feature_list.json")

# Load artifacts
kmeans = joblib.load(KMEANS_PATH)
scaler = joblib.load(SCALER_PATH)

with open(FEATURES_PATH, "r") as f:
    features = json.load(f)

st.subheader("Input Features")

# Sliders matching the Mall dataset feature ranges
income = st.slider("Annual Income (k$)", min_value=0, max_value=150, value=60, step=1)
spending = st.slider("Spending Score (1-100)", min_value=1, max_value=100, value=50, step=1)

# Build input DataFrame in correct order
input_df = pd.DataFrame([[income, spending]], columns=features)

if st.button("Assign Segment"):
    X_scaled = scaler.transform(input_df.values)
    cluster = int(kmeans.predict(X_scaled)[0])

    st.success(f"Assigned Customer Segment (Cluster): **{cluster}**")
    st.write("Customers in the same cluster share similar income and spending behavior patterns.")

st.caption("Unsupervised Learning – KMeans Customer Segmentation (k=5)")
