import numpy as np
import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

THRESHOLD = 0.297  # chosen on training data in train.py
TYPES = {"L": 0, "M": 1, "H": 2}


def features(air, process, speed, torque, wear, kind):
    return {
        "type": kind, "air_temperature": air, "process_temperature": process,
        "rotational_speed": speed, "torque": torque, "tool_wear": wear,
        "temp_diff": process - air,
        "power": torque * speed * 2 * np.pi / 60,
        "wear_torque": wear * torque,
    }


@st.cache_resource(show_spinner="Training the model...")
def load_model():
    df = pd.read_csv("ai4i2020.csv")
    X = pd.DataFrame(features(
        df["Air temperature [K]"], df["Process temperature [K]"],
        df["Rotational speed [rpm]"], df["Torque [Nm]"],
        df["Tool wear [min]"], df["Type"].map(TYPES)))
    y = df["Machine failure"]
    X_train, _, y_train, _ = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42)
    model = RandomForestClassifier(
        n_estimators=300, class_weight="balanced", random_state=42)
    return model.fit(X_train, y_train)


st.title("Machine Failure Predictor")
st.caption("Trained on the synthetic AI4I 2020 dataset (UCI). A demo, not for real machines.")

kind = st.selectbox("Product quality type", list(TYPES))
air = st.slider("Air temperature (K)", 295.0, 305.0, 300.0, 0.1)
process = st.slider("Process temperature (K)", 305.0, 314.0, 310.0, 0.1)
speed = st.slider("Rotational speed (rpm)", 1150, 2900, 1500)
torque = st.slider("Torque (Nm)", 3.0, 77.0, 40.0, 0.1)
wear = st.slider("Tool wear (min)", 0, 255, 100)

row = pd.DataFrame([features(air, process, speed, torque, wear, TYPES[kind])])
score = load_model().predict_proba(row)[0, 1]

st.metric("Failure risk score", f"{score:.2f}", help=f"Alert at {THRESHOLD} or above")
if score >= THRESHOLD:
    st.error("Alert: inspect this machine")
else:
    st.success("No alert")
