import streamlit as st
import numpy as np
import tensorflow as tf
import joblib

# ==============================
# LOAD MODEL AND SCALER
# ==============================

model = tf.keras.models.load_model(
    "delay_model.keras",
    compile=False
)

scaler = joblib.load("scaler.pkl")

# ==============================
# PAGE CONFIG
# ==============================

st.set_page_config(
    page_title="Delivery Delay Prediction",
    page_icon="🚚",
    layout="centered"
)

# ==============================
# TITLE
# ==============================

st.title("🚚 Delivery Delay Prediction")

st.write(
    "AI-based logistics shipment delay prediction system "
    "using LSTM deep learning model."
)

# ==============================
# SHIPMENT DETAILS
# ==============================

st.header("Shipment Details")

# --------------------------------
# NUMERICAL INPUTS
# --------------------------------

transit_duration = st.number_input(
    "Transit Duration (Hours)",
    min_value=0.0,
    value=283.0
)

temperature = st.slider(
    "Container Temperature (°C)",
    min_value=-30,
    max_value=50,
    value=-23
)

humidity = st.slider(
    "Humidity (%)",
    min_value=0,
    max_value=100,
    value=81
)

shipment_value = st.number_input(
    "Shipment Value ($)",
    min_value=0.0,
    value=78043.0
)

# --------------------------------
# DROPDOWN INPUTS
# --------------------------------

container_type = st.selectbox(
    "Container Type",
    [
        "Reefer",
        "Dry",
        "Tank"
    ]
)

cargo_type = st.selectbox(
    "Cargo Type",
    [
        "Frozen Food",
        "Electronics",
        "Chemicals",
        "Textiles",
        "Medical Supplies"
    ]
)

carrier_name = st.selectbox(
    "Carrier Name",
    [
        "Maersk",
        "DHL",
        "FedEx",
        "BlueDart"
    ]
)

shipment_status = st.selectbox(
    "Shipment Status",
    [
        "Dispatched",
        "In Transit",
        "Hub Arrival",
        "Out for Delivery"
    ]
)

origin_country = st.selectbox(
    "Origin Country",
    [
        "US",
        "India",
        "China",
        "Germany"
    ]
)

destination_country = st.selectbox(
    "Destination Country",
    [
        "UAE",
        "India",
        "Singapore",
        "UK"
    ]
)

# ==============================
# ENCODING MAPS
# ==============================

container_map = {
    "Reefer": 0,
    "Dry": 1,
    "Tank": 2
}

cargo_map = {
    "Frozen Food": 0,
    "Electronics": 1,
    "Chemicals": 2,
    "Textiles": 3,
    "Medical Supplies": 4
}

carrier_map = {
    "Maersk": 0,
    "DHL": 1,
    "FedEx": 2,
    "BlueDart": 3
}

status_map = {
    "Dispatched": 0,
    "In Transit": 1,
    "Hub Arrival": 2,
    "Out for Delivery": 3
}

country_map = {
    "US": 0,
    "India": 1,
    "China": 2,
    "Germany": 3,
    "UAE": 4,
    "Singapore": 5,
    "UK": 6
}

# ==============================
# PREDICT BUTTON
# ==============================

if st.button("Predict Delivery Status"):

    # CREATE INPUT ARRAY

    data = np.array([[
        transit_duration,
        temperature,
        humidity,
        shipment_value,
        container_map[container_type],
        cargo_map[cargo_type],
        carrier_map[carrier_name],
        status_map[shipment_status],
        country_map[origin_country],
        country_map[destination_country]
    ]])

    # SCALE INPUT DATA

    data = scaler.transform(data)

    # RESHAPE FOR LSTM

    data = data.reshape((1, 1, 10))

    # MODEL PREDICTION

    prediction = model.predict(data)

    probability = prediction[0][0]

    # ==============================
    # RESULTS
    # ==============================

    st.header("Prediction Result")

    st.write(f"Delay Probability: {probability:.2f}")

    if probability > 0.5:
        st.error("⚠ Shipment Delayed")
    else:
        st.success("✅ Shipment On Time")

    # ==============================
    # SHIPMENT INSIGHTS
    # ==============================

    st.header("Shipment Insights")

    if transit_duration > 300:
        st.warning(
            "High transit duration may increase delay risk."
        )

    if humidity > 85:
        st.warning(
            "High humidity detected."
        )

    if shipment_value > 100000:
        st.info(
            "High-value shipment detected."
        )

    if container_type == "Reefer":
        st.info(
            "Cold-chain logistics shipment."
        )

    if shipment_status == "Hub Arrival":
        st.warning(
            "Shipment currently waiting at logistics hub."
        )

    if shipment_status == "Out for Delivery":
        st.success(
            "Shipment is near final destination."
        )

# ==============================
# FOOTER
# ==============================

st.markdown("---")

st.caption(
    "Deep Learning-Based Logistics Delay Prediction "
    "System using LSTM and Streamlit"
)