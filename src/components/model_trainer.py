import os
import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import accuracy_score, classification_report, r2_score, mean_squared_error
from sklearn.model_selection import train_test_split, cross_val_score, KFold


class ModelTrainer:
    def __init__(self, model_dir: str = "artifacts/models"):
        self.model_dir = model_dir
        os.makedirs(self.model_dir, exist_ok=True)
        self.model = None

    def _save_model(self, model, name):
        path = os.path.join(self.model_dir, name)
        joblib.dump(model, path)
        print(f"💾 Model saved at: {path}")

    def train_and_evaluate(self, X_train, X_test, y_train, y_test, task: str = "classification"):
        """
        Unified training method for classification & regression.
        Stronger regularization applied here to reduce overfitting.
        Returns trained model.
        """
        print("\n⚙️ Training model and evaluating performance...")

        # -------------------
        # Classification
        # -------------------
        if task == "classification":
            # STRONGER regularization:
            # - shallower trees
            # - larger min_samples_leaf and min_samples_split
            # - fewer features per split (log2)
            # - use bootstrap
            model = RandomForestClassifier(
                n_estimators=100,
                max_depth=4,               # shallower
                min_samples_split=12,
                min_samples_leaf=8,        # larger leaf
                max_features='log2',       # more randomness
                bootstrap=True,
                random_state=42,
                n_jobs=-1
            )

            # train/val split to check for overfitting
            X_train_sub, X_val, y_train_sub, y_val = train_test_split(
                X_train, y_train, test_size=0.2, random_state=42, stratify=y_train
            )

            model.fit(X_train_sub, y_train_sub)

            # validation
            val_pred = model.predict(X_val)
            val_acc = accuracy_score(y_val, val_pred)
            print(f"🧪 Validation Accuracy: {val_acc * 100:.2f}%")

            # cross-val on full training for additional signal
            try:
                cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring="accuracy", n_jobs=-1)
                print(f"🔁 CV Accuracy: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
            except Exception:
                pass

            # test
            test_pred = model.predict(X_test)
            test_acc = accuracy_score(y_test, test_pred)
            print(f"✅ Final Test Accuracy: {test_acc * 100:.2f}%")
            print("\n📊 Classification Report:\n", classification_report(y_test, test_pred))

            # save
            self._save_model(model, "classification_model.pkl")
            self.model = model
            return model

        # -------------------
        # Regression
        # -------------------
        else:
            model = RandomForestRegressor(
                n_estimators=120,
                max_depth=6,
                min_samples_split=10,
                min_samples_leaf=6,
                max_features='log2',
                bootstrap=True,
                random_state=42,
                n_jobs=-1
            )

            # train/val split
            X_train_sub, X_val, y_train_sub, y_val = train_test_split(
                X_train, y_train, test_size=0.2, random_state=42
            )

            model.fit(X_train_sub, y_train_sub)

            # validation
            val_pred = model.predict(X_val)
            val_r2 = r2_score(y_val, val_pred)
            print(f"🧪 Validation R² Score: {val_r2:.4f}")

            # optional CV (KFold for regression)
            try:
                kf = KFold(n_splits=5, shuffle=True, random_state=42)
                cv_scores = cross_val_score(model, X_train, y_train, cv=kf, scoring="r2", n_jobs=-1)
                print(f"🔁 CV R²: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
            except Exception:
                pass

            # test
            test_pred = model.predict(X_test)
            test_r2 = r2_score(y_test, test_pred)
            mse = mean_squared_error(y_test, test_pred)
            rmse = np.sqrt(mse)
            print(f"✅ Final R² Score: {test_r2:.4f}")
            print(f"✅ RMSE: {rmse:.4f}")

            # save
            self._save_model(model, "regression_model.pkl")
            self.model = model
            return model
