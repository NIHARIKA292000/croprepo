import os
import pandas as pd
import numpy as np
import joblib
from sklearn.preprocessing import StandardScaler, LabelEncoder


class DataTransformation:
    def __init__(self, transformer_dir: str = "artifacts/transformers"):
        self.transformer_dir = transformer_dir
        os.makedirs(self.transformer_dir, exist_ok=True)

        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        self.cat_encoders = {}  # store encoders for categorical features

    def fit_transform(self, train_path: str, test_path: str, target_col: str, task: str = "classification"):
        print(f"\n🔄 Transforming data for target column: {target_col}")

        # Load datasets
        train_df = pd.read_csv(train_path)
        test_df = pd.read_csv(test_path)

        # Split into features and target
        X_train = train_df.drop(columns=[target_col])
        y_train = train_df[target_col]
        X_test = test_df.drop(columns=[target_col])
        y_test = test_df[target_col]

        # Encode target only for classification
        if task == "classification" and (y_train.dtype == "object" or str(y_train.dtype).startswith("category")):
            y_train = self.label_encoder.fit_transform(y_train)
            y_test = self.label_encoder.transform(y_test)

            encoder_path = os.path.join(self.transformer_dir, f"{target_col}_label_encoder.npy")
            np.save(encoder_path, self.label_encoder.classes_)
            print(f"💾 Label encoder saved at: {encoder_path}")

        # Identify numeric and categorical columns
        numeric_cols = X_train.select_dtypes(include=np.number).columns.tolist()
        categorical_cols = X_train.select_dtypes(exclude=np.number).columns.tolist()

        print(f"📊 Numeric columns: {numeric_cols}")
        print(f"🔠 Categorical columns: {categorical_cols}")

        # =============================
        # ✅ SCALE NUMERIC FEATURES
        # =============================
        X_train_scaled = X_train.copy()
        X_test_scaled = X_test.copy()

        if numeric_cols:
            self.scaler.fit(X_train[numeric_cols])
            X_train_scaled[numeric_cols] = self.scaler.transform(X_train[numeric_cols])
            X_test_scaled[numeric_cols] = self.scaler.transform(X_test[numeric_cols])

            scaler_path = os.path.join(self.transformer_dir, f"{target_col}_scaler.pkl")
            joblib.dump(self.scaler, scaler_path)
            print(f"💾 Scaler saved at: {scaler_path}")

        # =============================
        # ✅ ENCODE CATEGORICAL FEATURES
        # =============================
        for col in categorical_cols:
            le = LabelEncoder()
            X_train_scaled[col] = le.fit_transform(X_train[col].astype(str))
            X_test_scaled[col] = le.transform(X_test[col].astype(str))
            self.cat_encoders[col] = le

            encoder_path = os.path.join(self.transformer_dir, f"{col}_encoder.npy")
            np.save(encoder_path, le.classes_)
            print(f"💾 Encoder saved for column: {col} → {encoder_path}")

        print("✅ Data transformation completed successfully!\n")

        return X_train_scaled, X_test_scaled, y_train, y_test
