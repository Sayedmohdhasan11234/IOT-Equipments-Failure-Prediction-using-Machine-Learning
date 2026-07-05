import streamlit as st
import pickle
import numpy as np

# 1. MUST BE THE FIRST STREAMLIT COMMAND
st.set_page_config(page_title="IoT Equipment Failure Prediction", layout="wide")

# 2. Load the trained model
MODEL_PATH = "model (3).pkl"

@st.cache_resource
def load_model():
    with open(MODEL_PATH, "rb") as file:
        model = pickle.load(file)
    return model

try:
    model = load_model()
except FileNotFoundError:
    st.error(f"Could not find `{MODEL_PATH}`. Please make sure it's in the same folder as this script.")
    st.stop()

# 3. Streamlit UI Layout
st.title("⚙️ IoT Equipment Failure Prediction App")
st.write("Enter the operational and sensor data below to predict if the equipment has a fault.")

st.markdown("---")

# 4. Dynamic Feature Inputs layout matching the 18 expected features
st.subheader("🔧 Enter Sensor Metrics")

col1, col2, col3 = st.columns(3)

with col1:
    sensor_id = st.number_input("Sensor ID (Encoded Integer)", min_value=0, max_value=100, value=50, step=1)
    temperature = st.number_input("Temperature", value=50.0, step=0.1)
    vibration = st.number_input("Vibration", value=100.0, step=0.1)
    pressure = st.number_input("Pressure", value=200.0, step=0.1)
    fft_feature1 = st.number_input("FFT Feature 1", value=0.5, step=0.01)
    fft_feature2 = st.number_input("FFT Feature 2", value=0.5, step=0.01)

with col2:
    norm_temp = st.number_input("Normalized Temperature", value=0.5, step=0.01)
    norm_vib = st.number_input("Normalized Vibration", value=0.5, step=0.01)
    norm_press = st.number_input("Normalized Pressure", value=0.5, step=0.01)
    norm_volt = st.number_input("Normalized Voltage", value=0.5, step=0.01)
    norm_curr = st.number_input("Normalized Current", value=0.5, step=0.01)
    anomaly_score = st.number_input("Anomaly Score", value=0.5, step=0.01)

with col3:
    fault_type = st.selectbox("Fault Type (Encoded)", options=[0, 1, 2, 3], format_func=lambda x: f"Type {x}")
    power_consumption = st.number_input("Power Consumption (Voltage * Current)", value=2000.0, step=10.0)
    year = st.number_input("Year", min_value=2015, max_value=2030, value=2015, step=1)
    month = st.slider("Month", min_value=1, max_value=12, value=1)
    day = st.slider("Day", min_value=1, max_value=31, value=1)
    hour = st.slider("Hour", min_value=0, max_value=23, value=12)

st.markdown("---")

# 5. Prediction Logic
if st.button("Predict Equipment Status", type="primary"):
    
    # Pack exactly 18 features in the sequence they were structured in the training dataset X
    input_data = np.array([[
        sensor_id, temperature, vibration, pressure, fft_feature1, fft_feature2,
        norm_temp, norm_vib, norm_press, norm_volt, norm_curr, anomaly_score,
        fault_type, power_consumption, year, month, day, hour
    ]])
    
    # Make prediction
    prediction = model.predict(input_data)
    
    # Check if model supports probability estimates
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(input_data)[0]
        failure_prob = probabilities[1] * 100
    else:
        failure_prob = None

    # Display Results
    st.subheader("Analysis Result:")
    if prediction[0] == 1:
        st.error("🚨 **Warning: Potential Equipment Failure Detected!**")
        if failure_prob is not None:
            st.write(f"Failure Confidence: **{failure_prob:.2f}%**")
    else:
        st.success("✅ **Normal Operation: Equipment is functioning normally.**")
        if failure_prob is not None:
            st.write(f"Normal Operation Confidence: **{(probabilities[0] * 100):.2f}%**")