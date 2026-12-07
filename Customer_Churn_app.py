import joblib
import pandas as pd
import streamlit as st

# 1. Load the saved model
model = joblib.load('Customer_Churn_model.pkl')

#2. The title of the page
st.title('Will the customer stay')
st.write('Move the slider, then click predict.')

#3. The inputs from the user
hours_studied = st.slider("Hours studied", 0.0, 10.0, 5.0, 0.5)
attendance_pct = st.slider("Attendance (%)", 40, 100, 80)
previous_score = st.slider("previous score", 0, 100, 60)

#4. when the button is clicked, make a prediction
if st.button("predict"):
    new_student = pd.DataFrame(
        {
            "hours_studied": [hours_studied],
            "attendance_pct": [attendance_pct],
            "previous_score": [previous_score],
        }
    )

    prediction = model.predict(new_student)[0]
    chance = model.predict_proba(new_student)[0][1]

    if prediction == 1:
        st.success(f"This student will probably PASS. Chance of passing: {chance:.0%}")
    else:
        st.error(f"This student will probably FAIL. Chance of passing: {chance:.0%}")