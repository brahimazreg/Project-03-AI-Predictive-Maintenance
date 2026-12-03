import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st

from src.models.predict import load_model, predict_failure


# Page configuration
LOGO_PATH = PROJECT_ROOT / "assets" / "predictive_maintenance_logo.png"

st.set_page_config(
    page_title="AI Predictive Maintenance",
    page_icon=str(LOGO_PATH),
    layout="wide"
)


# Load trained model
@st.cache_resource
def get_model():
    return load_model("Xgboost__balanced.pkl")


model = get_model()


# Sidebar navigation
st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Select a page",
    ["Home", "Machine Prediction"]
)


# HOME PAGE
if page == "Home":

    col1, col2 = st.columns([1, 5])

    with col1:
        st.image(str(LOGO_PATH), width=130)

    with col2:
        st.title("AI-Powered Predictive Maintenance")
        st.subheader("Oil & Gas Equipment")

    st.divider()

    st.write(
        """
        This application uses Machine Learning to predict
        potential equipment failures in industrial environments.

        The goal is to support predictive maintenance,
        reduce unexpected downtime, and improve equipment reliability.
        """
    )
    

    st.divider()

    col1, col2, col3 = st.columns(3)

    col1.metric("Dataset Records", "10,000")
    col2.metric("Failure Cases", "339")
    col3.metric("Best Model", "XGBoost")


# MACHINE PREDICTION PAGE
elif page == "Machine Prediction":

    st.title("Machine Failure Prediction")

    st.write(
        "Enter the machine operating conditions below."
    )

    machine_type = st.selectbox(
        "Machine Type",
        ["L", "M", "H"]
    )

    air_temperature = st.number_input(
        "Air Temperature [K]",
        min_value=250.0,
        max_value=350.0,
        value=300.0
    )

    process_temperature = st.number_input(
        "Process Temperature [K]",
        min_value=250.0,
        max_value=400.0,
        value=310.0
    )

    rotational_speed = st.number_input(
        "Rotational Speed [rpm]",
        min_value=0,
        max_value=5000,
        value=1500
    )

    torque = st.number_input(
        "Torque [Nm]",
        min_value=0.0,
        max_value=100.0,
        value=45.0
    )

    tool_wear = st.number_input(
        "Tool Wear [min]",
        min_value=0,
        max_value=300,
        value=180
    )

    if st.button("Predict Machine Failure", type="primary"):

        machine_data = {
            "Type": machine_type,
            "Air temperature [K]": air_temperature,
            "Process temperature [K]": process_temperature,
            "Rotational speed [rpm]": rotational_speed,
            "Torque [Nm]": torque,
            "Tool wear [min]": tool_wear
        }

        prediction, probability = predict_failure(
            model,
            machine_data
        )

        st.divider()

        st.subheader("Prediction Results")

        st.metric(
            "Failure Probability",
            f"{probability:.2%}"
        )

        if prediction == 1:
            st.error("Machine Failure Predicted")
            st.warning(
                "Consider inspecting the machine and reviewing its operating conditions."
            )
        else:
            st.success("Machine Operating Normally")