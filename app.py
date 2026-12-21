import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path

# ===============================
# LOAD MODEL
# ===============================

package = joblib.load(Path(__file__).with_name("fuel_efficiency_rf_model.pkl"))

model = package["model"]
feature_cols = package["feature_cols"]
inverse_target_mapping = package["inverse_target_mapping"]

# ===============================
# STREAMLIT PAGE CONFIG
# ===============================

st.set_page_config(
    page_title="Fuel Efficiency Classification",
    page_icon="🚗",
    layout="centered"
)

st.title("🚗 Fuel Efficiency Classification")
st.write(
    "Aplikasi ini digunakan untuk memprediksi tingkat efisiensi bahan bakar kendaraan "
    "berdasarkan karakteristik kendaraan dan perjalanan."
)

# ===============================
# INPUT USER
# ===============================

st.subheader("Input Data Kendaraan dan Perjalanan")

vehicle_type = st.selectbox(
    "Vehicle Type",
    ["Sedan", "SUV", "Hatchback", "MUV", "Luxury"]
)

fuel_type = st.selectbox(
    "Fuel Type",
    ["Petrol", "Diesel", "Hybrid"]
)

distance_km = st.number_input(
    "Distance (km)",
    min_value=0.1,
    max_value=1000.0,
    value=100.0,
    step=1.0
)

trip_duration_hr = st.number_input(
    "Trip Duration (hour)",
    min_value=0.1,
    max_value=24.0,
    value=2.0,
    step=0.1
)

base_mileage_kmpl = st.number_input(
    "Base Mileage (km/L)",
    min_value=1.0,
    max_value=50.0,
    value=15.0,
    step=0.1
)

# ===============================
# FEATURE ENGINEERING
# ===============================

avg_speed_kmph = distance_km / trip_duration_hr
avg_speed_kmph = float(np.clip(avg_speed_kmph, 1, 200))

if distance_km < 50:
    trip_category_clean = "Short (<50 km)"
elif distance_km < 200:
    trip_category_clean = "Medium (50–200 km)"
elif distance_km <= 400:
    trip_category_clean = "Long (200–400 km)"
else:
    trip_category_clean = "Very Long (>400 km)"

# ===============================
# CREATE INPUT DATAFRAME
# ===============================

input_data = pd.DataFrame([{
    "vehicle_type": vehicle_type,
    "fuel_type": fuel_type,
    "trip_category_clean": trip_category_clean,
    "distance_km": distance_km,
    "trip_duration_hr": trip_duration_hr,
    "avg_speed_kmph": avg_speed_kmph,
    "base_mileage_kmpl": base_mileage_kmpl
}])

# Pastikan urutan kolom sama dengan model
input_data = input_data[feature_cols]

# ===============================
# PREDICTION
# ===============================

if st.button("Predict Fuel Efficiency"):
    prediction = model.predict(input_data)

    # Ambil hasil prediksi sebagai angka tunggal
    prediction_value = int(np.ravel(prediction)[0])

    # Ubah angka prediksi menjadi label kelas
    predicted_label = inverse_target_mapping[prediction_value]

    st.subheader("Prediction Result")

    if predicted_label == "Poor":
        st.error(f"Predicted Efficiency Level: {predicted_label}")
    elif predicted_label == "Average":
        st.warning(f"Predicted Efficiency Level: {predicted_label}")
    elif predicted_label == "Good":
        st.success(f"Predicted Efficiency Level: {predicted_label}")
    elif predicted_label == "Excellent":
        st.info(f"Predicted Efficiency Level: {predicted_label}")

    st.write("Keterangan:")
    st.write("- Poor: Efisiensi bahan bakar rendah")
    st.write("- Average: Efisiensi bahan bakar sedang")
    st.write("- Good: Efisiensi bahan bakar baik")
    st.write("- Excellent: Efisiensi bahan bakar sangat baik")
