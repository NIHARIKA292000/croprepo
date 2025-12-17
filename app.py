import streamlit as st
from src.pipeline.predict_pipeline import PredictPipeline

st.set_page_config(page_title="🌱 Crop Dashboard", page_icon="🌾", layout="centered")

predictor = PredictPipeline()

st.markdown(
    """
    <h1 style='text-align: center; color: #2E8B57;'>🌱 Crop Recommendation & Yield Prediction Dashboard</h1>
    <hr style='border:2px solid #2E8B57'>
    """,
    unsafe_allow_html=True
)

tab1, tab2 = st.tabs(["🌿 Crop Recommendation", "🌾 Yield Prediction"])

with tab1:
    st.header("Crop Recommendation")
    st.markdown("<div style='color:#4682B4;'>Enter soil and climate details below:</div>", unsafe_allow_html=True)
    N = st.number_input("Nitrogen (N)", min_value=0.0, value=90.0, help="Amount of Nitrogen in soil (kg/ha)")
    P = st.number_input("Phosphorus (P)", min_value=0.0, value=42.0, help="Amount of Phosphorus in soil (kg/ha)")
    K = st.number_input("Potassium (K)", min_value=0.0, value=43.0, help="Amount of Potassium in soil (kg/ha)")
    temperature = st.number_input("Temperature (°C)", value=20.5, help="Average temperature (°C)")
    humidity = st.number_input("Humidity (%)", value=80.0, help="Average humidity (%)")
    ph = st.number_input("pH", value=6.5, help="Soil pH value")
    rainfall = st.number_input("Rainfall (mm)", value=200.0, help="Annual rainfall (mm)")

    if st.button("Recommend Crop", key="crop_btn"):
        crop_input = {
            "N": N,
            "P": P,
            "K": K,
            "temperature": temperature,
            "humidity": humidity,
            "ph": ph,
            "rainfall": rainfall
        }
        result = predictor.predict_crop(crop_input)
        st.success(f"🌱 Recommended Crop: **{result.capitalize()}**")

with tab2:
    st.header("Yield Prediction")
    st.markdown("<div style='color:#B8860B;'>Enter regional and environmental details below:</div>", unsafe_allow_html=True)
    state_name = st.text_input("State Name", value="", help="Enter the state name (e.g., Karnataka)")
    dist_name = st.text_input("District Name", value="", help="Enter the district name (e.g., Bangalore)")
    crop = st.text_input("Crop", value="", help="Enter the crop name (e.g., Rice)")
    year = st.number_input("Year", min_value=1900, max_value=2100, value=2020, help="Year of prediction")
    area_ha = st.number_input("Area (ha)", min_value=0.0, value=0.0, help="Cultivated area in hectares")
    temperature_c = st.number_input("Temperature (°C)", value=0.0, help="Average temperature (°C)")
    rainfall_mm = st.number_input("Rainfall (mm)", value=0.0, help="Annual rainfall (mm)")
    humidity_perc = st.number_input("Humidity (%)", value=0.0, help="Average humidity (%)")

    if st.button("Predict Yield", key="yield_btn"):
        yield_input = {
            "State Name": state_name,
            "Dist Name": dist_name,
            "Crop": crop,
            "Year": int(year),
            "Area_ha": area_ha,
            "Temperature_C": temperature_c,
            "Rainfall_mm": rainfall_mm,
            "Humidity_%": humidity_perc
        }
        result = predictor.predict_yield(yield_input)
        st.success(f"🌾 Predicted Yield: **{result:.2f} kg/ha**")

