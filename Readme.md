# 🌱 Crop Recommendation and Yield Prediction for Indian Agriculture

## Overview

This project provides an intelligent dashboard for Indian agriculture, enabling farmers and agronomists to:
- **Recommend the best crop** for a given set of soil and climate conditions.
- **Predict expected crop yield** based on regional and environmental data.

The solution leverages machine learning models trained on historical datasets, and offers an interactive, user-friendly interface built with Streamlit.

---

## Features

- **Crop Recommendation:**  
  Suggests the most suitable crop based on soil nutrients (N, P, K), temperature, humidity, pH, and rainfall.

- **Yield Prediction:**  
  Estimates the expected yield (kg/ha) for a selected crop and region using only 8 key features:
  - State Name
  - District Name
  - Crop
  - Year
  - Area (ha)
  - Temperature (°C)
  - Rainfall (mm)
  - Humidity (%)

- **Interactive Dashboard:**  
  Colourful Streamlit web app with easy-to-use forms and instant results.

---

## Workflow

1. **Data Ingestion & Preprocessing:**  
   - Loads and cleans historical crop and yield datasets.
   - Encodes categorical features and scales numeric features.

2. **Model Training:**  
   - Trains a classification model for crop recommendation.
   - Trains a regression model for yield prediction using only the selected 8 features.
   - Saves trained models and transformers for later use.

3. **Prediction Pipeline:**  
   - Loads models and encoders.
   - Accepts user input, processes it, and returns predictions.

4. **Dashboard:**  
   - Streamlit app (`app.py`) provides two tabs:
     - Crop Recommendation
     - Yield Prediction

---

## How to Run

1. **Install dependencies:**
   ```sh
   pip install -r requirements.txt
   ```

2. **Train the models:**
   ```sh
   python -m src.pipeline.training_pipeline
   ```

3. **Launch the dashboard:**
   ```sh
   streamlit run app.py
   ```

---



