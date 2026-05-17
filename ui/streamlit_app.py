import streamlit as st
import requests
import json
import numpy as np

# API Endpoint
API_URL = "http://localhost:8000/predict"

st.set_page_config(page_title="Fraud Detection System", layout="wide")

st.title("🛡️ Credit Card Fraud Detection System")
st.markdown("Enter transaction details to check if it's likely fraudulent.")

# Sidebar for controls or standard inputs
st.sidebar.header("Input Options")
input_mode = st.sidebar.radio("Input Mode", ["Manual Entry", "Random Generaton"])

if input_mode == "Manual Entry":
    st.subheader("Transaction Details")
    
    col1, col2 = st.columns(2)
    with col1:
        time_val = st.number_input("Time (Seconds since start)", min_value=0.0, value=100.0)
        amount_val = st.number_input("Amount ($)", min_value=0.0, value=50.0)
    
    # Just show a few V features for brevity in manual mode, or all if needed.
    # For a real scalable UI, we might hide V1-V28 or group them.
    # Let's show all in an expander.
    
    with st.expander("PCA Features (V1-V28)", expanded=False):
        v_features = {}
        cols = st.columns(4)
        for i in range(1, 29):
            with cols[(i-1)%4]:
                v_features[f'V{i}'] = st.number_input(f'V{i}', value=0.0)

    if st.button("Analyze Transaction"):
        # Construct payload
        payload = {
            "Time": time_val,
            "Amount": amount_val,
            **v_features
        }
        
        try:
            with st.spinner("Analyzing..."):
                response = requests.post(API_URL, json=payload)
                
            if response.status_code == 200:
                result = response.json()
                prob = result['probability']
                is_fraud = result['is_fraud']
                
                st.markdown("### Analysis Result")
                if is_fraud:
                    st.error(f"🚨 FRAUD DETECTED! (Probability: {prob:.2%})")
                else:
                    st.success(f"✅ Transaction Legit (Probability: {prob:.2%})")
            else:
                st.error(f"Error: {response.status_code} - {response.text}")
                
        except requests.exceptions.ConnectionError:
            st.error("Could not connect to API. Is the backend running?")

elif input_mode == "Random Generaton":
    st.subheader("Simulate Transaction")
    
    fraud_sim = st.checkbox("Simulate Fraud Pattern (Higher Amounts, Deviant V-Features)")
    
    if st.button("Generate & Analyze"):
        # Generate random values
        time_val = np.random.uniform(0, 10000)
        
        if fraud_sim:
            amount_val = np.random.uniform(500, 5000)
            v_vals = {f'V{i}': np.random.normal(5, 2) for i in range(1, 29)} # Shifted mean
        else:
            amount_val = np.random.uniform(10, 500)
            v_vals = {f'V{i}': np.random.normal(0, 1) for i in range(1, 29)} # Standard normal
            
        payload = {
            "Time": time_val,
            "Amount": amount_val,
            **v_vals
        }
        
        # Display generated data
        st.write("Generated Data Snapshot:")
        st.json({k: v for k, v in payload.items() if k in ['Time', 'Amount', 'V1', 'V2']}) # Show subset
        
        try:
            with st.spinner("Analyzing..."):
                response = requests.post(API_URL, json=payload)
                
            if response.status_code == 200:
                result = response.json()
                prob = result['probability']
                is_fraud = result['is_fraud']
                
                st.markdown("### Analysis Result")
                col_res1, col_res2 = st.columns(2)
                with col_res1:
                    st.metric("Fraud Probability", f"{prob:.2%}")
                with col_res2:
                    if is_fraud:
                        st.error("🚨 FRAUD")
                    else:
                        st.success("✅ LEGIT")
            else:
                st.error(f"Error: {response.status_code} - {response.text}")
                
        except requests.exceptions.ConnectionError:
            st.error("Could not connect to API. Is the backend running?")
