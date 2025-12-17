import os
import joblib
import numpy as np
import pandas as pd

class PredictPipeline:
    def __init__(self):
        # Paths for models and transformers
        self.classification_model_path = "artifacts/models/classification_model.pkl"
        self.regression_model_path = "artifacts/models/regression_model.pkl"

        self.class_scaler_path = "artifacts/transformers/classification/label_scaler.pkl"
        self.class_label_encoder_path = "artifacts/transformers/classification/label_label_encoder.npy"

        self.reg_scaler_path = "artifacts/transformers/regression/Yield_kg_per_ha_scaler.pkl"
        self.reg_encoders_dir = "artifacts/transformers/regression"

        # Load trained models and transformers
        print("\n🔍 Loading saved models and transformers...")

        self.class_model = joblib.load(self.classification_model_path)
        self.reg_model = joblib.load(self.regression_model_path)
        self.class_scaler = joblib.load(self.class_scaler_path)
        self.class_label_encoder = np.load(self.class_label_encoder_path, allow_pickle=True)

        # Load regression encoders dynamically
        self.reg_scaler = joblib.load(self.reg_scaler_path)
        self.reg_encoders = self._load_regression_encoders()

        print("✅ Models and transformers loaded successfully!\n")

    def _load_regression_encoders(self):
        """Load all .npy categorical encoders for regression"""
        encoders = {}
        for file in os.listdir(self.reg_encoders_dir):
            if file.endswith("_encoder.npy"):
                col_name = file.replace("_encoder.npy", "")
                encoders[col_name] = np.load(os.path.join(self.reg_encoders_dir, file), allow_pickle=True)
        return encoders

    def predict_crop(self, input_data: dict):
        """Predict the best crop based on soil and climate conditions"""

        input_df = pd.DataFrame([input_data])
        print("\n🌱 Input for crop recommendation:")
        print(input_df)

        # Scale numeric features
        scaled_values = self.class_scaler.transform(input_df)
        preds = self.class_model.predict(scaled_values)
        predicted_label = self.class_label_encoder[preds[0]]

        print(f"✅ Recommended Crop: {predicted_label}")
        return predicted_label

    def predict_yield(self, input_data: dict):
        """Predict expected crop yield based on regional and environmental data"""

        # Use only the 8 features expected by the model
        model_feature_names = [
            'State Name', 'Dist Name', 'Crop', 'Year', 'Area_ha',
            'Temperature_C', 'Rainfall_mm', 'Humidity_%'
        ]
        scaler_feature_names = ['Year', 'Area_ha', 'Temperature_C', 'Rainfall_mm', 'Humidity_%']

        input_df = pd.DataFrame([input_data])
        print("\n🌾 Input for yield prediction:")
        print(input_df)

        # Encode categorical columns using saved classes arrays
        for col, classes in self.reg_encoders.items():
            if col in input_df.columns:
                def encode_value(x):
                    x_lower = str(x).lower()
                    classes_lower = np.char.lower(classes.astype(str))
                    if x_lower in classes_lower:
                        code = int(np.where(classes_lower == x_lower)[0][0])
                        print(f"Encoding {col}: '{x}' -> {code}")
                        return code
                    else:
                        raise ValueError(f"Value '{x}' for column '{col}' not found in encoder classes: {classes}")
                input_df[col] = input_df[col].apply(encode_value)

        # Scale only numeric columns
        numeric_df = input_df[scaler_feature_names]
        numeric_scaled = self.reg_scaler.transform(numeric_df)
        numeric_scaled_df = pd.DataFrame(numeric_scaled, columns=scaler_feature_names)

        # Combine scaled numeric and encoded categorical columns
        final_df = pd.concat([
            input_df[['State Name', 'Dist Name', 'Crop']].reset_index(drop=True),
            numeric_scaled_df.reset_index(drop=True)
        ], axis=1)

        # Reorder columns to match model expectation
        final_df = final_df[model_feature_names]

        print("Final input to model:", final_df.columns.tolist())

        # Predict using the regression model
        preds = self.reg_model.predict(final_df)
        predicted_yield = preds[0]

        print(f"✅ Predicted Yield (kg/ha): {predicted_yield:.2f}")
        return predicted_yield

if __name__ == "__main__":
    predictor = PredictPipeline()

    # 🌾 Example Input for Crop Recommendation
    crop_input = {
        "N": 90,
        "P": 42,
        "K": 43,
        "temperature": 20.5,
        "humidity": 80.0,
        "ph": 6.5,
        "rainfall": 200.0
    }
    predictor.predict_crop(crop_input)

    # 🌱 Example Input for Yield Prediction (only 8 features)
    yield_input = {
        "State Name": "Karnataka",
        "Dist Name": "Bangalore",
        "Crop": "Rice",
        "Year": 2020,
        "Area_ha": 1500,
        "Temperature_C": 25.5,
        "Rainfall_mm": 900,
        "Humidity_%": 78
    }
    predictor.predict_yield(yield_input)