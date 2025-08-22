import streamlit as st
import pandas as pd
import joblib

# Load model
model = joblib.load("model.pkl")

st.title("🚢 Titanic Survival Prediction App")

st.write("Fill the passenger details below and predict survival:")

# User input fields
pclass = st.selectbox("Passenger Class (1 = 1st, 2 = 2nd, 3 = 3rd)", [1,2,3])
sex = st.selectbox("Sex", ["male", "female"])
age = st.slider("Age", 0, 80, 25)
sibsp = st.number_input("Number of siblings/spouses aboard", 0, 10, 0)
parch = st.number_input("Number of parents/children aboard", 0, 10, 0)
fare = st.number_input("Fare", 0.0, 600.0, 32.0)
embarked = st.selectbox("Port of Embarkation", ["C", "Q", "S"])

# Build dataframe for prediction
input_data = pd.DataFrame({
    "Pclass":[pclass],
    "Sex":[sex],
    "Age":[age],
    "SibSp":[sibsp],
    "Parch":[parch],
    "Fare":[fare],
    "Embarked":[embarked]
})

if st.button("Predict Survival"):
    prediction = model.predict(input_data)[0]
    prob = model.predict_proba(input_data)[0][1]
    if prediction == 1:
        st.success(f"✅ Survived! (Probability: {prob:.2f})")
    else:
        st.error(f"❌ Did not survive. (Probability: {prob:.2f})")
