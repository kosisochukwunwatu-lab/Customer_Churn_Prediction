import streamlit as st
import pandas as pd
import joblib

# load the saved machine learning model
model = joblib.load("Customer_Churn_model.pkl")

# set up the application
st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="centered"
)

# Application title
st.title("Customer Churn Prediction")
st.write(
    "This application predicts whether a customer"
    "is likely to leave a telecommunication company."
)

# Customer Information Form
st.header("Enter Customer Information")

with st.form("customer_information_form"):
    
    gender = st.selectbox("Gender", ["Female", "Male"])
    
    senior_citizen = st.selectbox(
        "Senior Citizen", [0, 1]
    )
    
    partner = st.selectbox("Partner", ["Yes", "No"])
    
    dependents = st.selectbox("Dependents", ["Yes", "No"])
    
    tenure = st.number_input(
        "Tenure (months)", min_value=0, max_value=72, value=12
    )
    
    phone_service = st.selectbox(
        "Phone Service", ["Yes", "No"]
    )
    
    multiple_lines = st.selectbox(
        "Multiple Lines", ["Yes", "No", "No Phone Service"]
    )
    
    internet_service = st.selectbox(
        "Internet Service", ["Dsl", "Fiber Optic", "No"]
        )
    
    online_security = st.selectbox(
        "Online security", ["Yes", "No", "No Internet Service"]
    )
    
    online_backup = st.selectbox(
        "Online Backup", ["Yes", "No", "No Internet Service"]
    )
    
    device_protection = st.selectbox(
        "Device Protection", ["Yes", "No", "No Internet Service"]
    )
    
    tech_support = st.selectbox(
        "Tech Support", ["Yes", "No", "No Internet Service"]
    )
    
    streaming_tv = st.selectbox(
        "Streaming TV", ["Yes", "No", "No Internet Service"]
    )
    
    streaming_movies = st.selectbox(
        "Streaming Movies", ["Yes", "No", "No Internet Service"]
    )
    
    contract = st.selectbox(
        "Contract", ["Month-To-Month", "One Year", "Two Years"]
    )
    
    paperless_billing = st.selectbox(
        "Paperless Billing", ["Yes", "No"]
    )
    
    payment_method = st.selectbox(
        "Payment Method",
        [
            "Electronic Check",
            "Mailed Check",
            "Bank Transfer (Automatic)",
            "Credit Card (Automatic)"
        ]
    )
    
    monthly_charges = st.number_input(
        "Monthly Charges ($)", min_value=0.0, value=50.0
    )
    
    total_charges = st.number_input(
        "Total Charges ($)", min_value=0.0, value=600.0
    )
    
    submitted = st.form_submit_button("Predict Customer Churn")
    
if submitted:
    
    input_data = pd.DataFrame([{
        "gender": gender,
        "SeniorCitizen": senior_citizen,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "PhoneService": phone_service,
        "MultipleLines": multiple_lines,
        "InternetService": internet_service,
        "OnlineSecurity": online_security,
        "OnlineBackup": online_backup,
        "DeviceProtection": device_protection,
        "TechSupport": tech_support,
        "StreamingTV": streaming_tv,
        "StreamingMovies": streaming_movies,
        "Contract": contract,
        "PaperlessBilling": paperless_billing,
        "PaymentMethod": payment_method,
        "MonthlyCharges": monthly_charges,
        "TotalCharges": total_charges
    }])
    
    prediction = model.predict(input_data)
    
    if prediction[0] ==1:
        st.error("This customer is likely to leave.")
    else:
        st.success("This customer is likely to stay.")
        
    probability = model.predict_proba(input_data)[0][1]
    
    st.write(
        f"Probability of customer leaving: {probability:.2%}"
    )