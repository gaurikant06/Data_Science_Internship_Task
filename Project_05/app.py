# Titanic Survival Prediction App
import os
import streamlit as st
import pandas as pd
import joblib

# Feature names used during model training
FEATURES = ["pclass", "sex", "age", "fare"]


# Load the machine learning model
@st.cache_resource
@st.cache_resource
def load_model():
    model_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model.joblib")
    model = joblib.load(model_path)
    return model


# Application title
st.title("Titanic Survival Prediction")

st.write(
    "This application predicts whether a passenger "
    "would have survived the Titanic disaster."
)

st.divider()

# Passenger details
st.header("Enter Passenger Details")

pclass = st.selectbox(
    "Passenger Class",
    [1, 2, 3]
)

sex = st.radio(
    "Gender",
    ["female", "male"],
    horizontal=True
)

age = st.slider(
    "Passenger Age",
    min_value=1,
    max_value=80,
    value=30
)

fare = st.slider(
    "Ticket Fare",
    min_value=0,
    max_value=500,
    value=30
)

st.divider()

# Prediction
if st.button("Predict Survival"):

    try:

        # Load saved model
        model = load_model()

        # Convert gender into numerical value
        gender_value = 1 if sex == "female" else 0

        # Create input DataFrame
        input_data = pd.DataFrame(
            [[pclass, gender_value, age, fare]],
            columns=FEATURES
        )

        # Make prediction
        prediction = model.predict(input_data)[0]

        # Get survival probability
        class_index = list(model.classes_).index(1)
        probability = model.predict_proba(input_data)[0][class_index]

        # Display prediction result
        st.subheader("Prediction Result")

        if prediction == 1:

            st.success("Passenger is likely to survive!")

        else:

            st.error("Passenger is unlikely to survive.")

        # Display probability
        st.metric(
            label="Estimated Survival Probability",
            value=f"{probability:.2%}"
        )

        st.progress(float(probability))

        st.caption(
            "This is an educational machine learning project "
            "based on historical Titanic passenger data."
        )

    except FileNotFoundError:

        st.error(
            "Model file not found. Please save model.joblib first."
        )

    except Exception as e:

        st.error(f"An error occurred: {e}")


# Footer
st.divider()

st.caption("Developed using Python, Machine Learning and Streamlit.")
