import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, classification_report, r2_score, mean_squared_error
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestRegressor
import joblib

from src.components.ingestion import DataIngestion
from src.components.transformation import DataTransformation
from src.components.model_trainer import ModelTrainer

def run_training():
    print("🚀 Starting the Crop Recommendation Training Pipeline...\n")

    plot_dir = "artifacts/plots"
    os.makedirs(plot_dir, exist_ok=True)

    # -------------------------
    # CLASSIFICATION
    # -------------------------
    print("\n===== 🧑‍🌾 Training Classification Model (Crop Recommendation) =====")
    raw_data_path = "notebook/data/Crop_recommendation.csv"
    processed_dir = "artifacts/processed/classification"

    ingestion = DataIngestion(data_path=raw_data_path, save_dir=processed_dir)
    train_path, test_path = ingestion.initiate_data_ingestion()

    transformer = DataTransformation(transformer_dir="artifacts/transformers/classification")
    X_train, X_test, y_train, y_test = transformer.fit_transform(
        train_path, test_path, target_col="label", task="classification"
    )

    trainer = ModelTrainer(model_dir="artifacts/models")
    model = trainer.train_and_evaluate(X_train, X_test, y_train, y_test, task="classification")

    preds = model.predict(X_test)

    # Confusion Matrix
    cm = confusion_matrix(y_test, preds)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm)
    disp.plot(cmap="viridis", xticks_rotation=90)
    plt.title("🌱 Classification Confusion Matrix")
    plt.tight_layout()
    cm_path = os.path.join(plot_dir, "classification_confusion_matrix.png")
    plt.savefig(cm_path)
    plt.show()
    plt.close()
    print(f"📊 Confusion matrix saved at: {cm_path}")

    # Metrics table
    report = classification_report(y_test, preds, output_dict=True)
    report_df = pd.DataFrame(report).transpose()
    metrics_path = os.path.join(plot_dir, "classification_metrics.csv")
    report_df.to_csv(metrics_path)
    print(f"📑 Classification metrics saved at: {metrics_path}")
    print(report_df.round(3))

    # -------------------------
    # REGRESSION (8 features only)
    # -------------------------
    print("\n===== 🌾 Training Regression Model (Crop Yield Prediction) [8 features] =====")
    raw_data_path_reg = "notebook/data/Custom_Crops_yield_Historical_Dataset.csv"
    df_reg = pd.read_csv(raw_data_path_reg)

    # Select only the 8 features
    selected_features = [
        'State Name', 'Dist Name', 'Crop', 'Year', 'Area_ha',
        'Temperature_C', 'Rainfall_mm', 'Humidity_%'
    ]
    target_col = 'Yield_kg_per_ha'

    # Encode categorical columns and save encoders
    categorical_cols = ['State Name', 'Dist Name', 'Crop']
    for col in categorical_cols:
        le = LabelEncoder()
        df_reg[col] = le.fit_transform(df_reg[col])
        np.save(f"artifacts/transformers/regression/{col}_encoder.npy", le.classes_)

    # Features and target
    X = df_reg[selected_features]
    y = df_reg[target_col]

    # Train-test split
    from sklearn.model_selection import train_test_split
    X_train_r, X_test_r, y_train_r, y_test_r = train_test_split(X, y, test_size=0.2, random_state=42)

    # Scale only numeric columns
    numeric_cols = ['Year', 'Area_ha', 'Temperature_C', 'Rainfall_mm', 'Humidity_%']
    scaler = StandardScaler()
    X_train_r[numeric_cols] = scaler.fit_transform(X_train_r[numeric_cols])
    X_test_r[numeric_cols] = scaler.transform(X_test_r[numeric_cols])

    # Save the scaler
    joblib.dump(scaler, "artifacts/transformers/regression/Yield_kg_per_ha_scaler.pkl")

    # Train regression model
    rf_reg = RandomForestRegressor(n_estimators=100, random_state=42)
    rf_reg.fit(X_train_r, y_train_r)

    # Save the model
    joblib.dump(rf_reg, "artifacts/models/regression_model.pkl")

    # Predictions
    preds_reg = rf_reg.predict(X_test_r)

    # Regression metrics
    test_r2 = r2_score(y_test_r, preds_reg)
    mse = mean_squared_error(y_test_r, preds_reg)
    rmse = np.sqrt(mse)

       # Scatter plot actual vs predicted
    plt.figure(figsize=(7, 7))
    sns.scatterplot(x=y_test_r, y=preds_reg, alpha=0.6, color='blue', label='Predicted vs Actual Points')

    # Perfect prediction line (y = x)
    min_val = min(y_test_r.min(), preds_reg.min())
    max_val = max(y_test_r.max(), preds_reg.max())
    plt.plot([min_val, max_val], [min_val, max_val], "r--", label="Perfect Prediction Line (y = x)")

    # Labels and title
    plt.xlabel("Actual Yield (kg/ha)", fontsize=12)
    plt.ylabel("Predicted Yield (kg/ha)", fontsize=12)
    plt.title("🌾 Regression: Actual vs Predicted Yield", fontsize=14)
    plt.legend(loc="upper left")
    plt.grid(True, linestyle="--", alpha=0.6)

    # Annotate metrics (moved to bottom-right for better visibility)
    textstr = f"$R^2$: {test_r2:.4f}\nRMSE: {rmse:.2f}"
    plt.text(
        0.95, 0.05, textstr,
        transform=plt.gca().transAxes,
        fontsize=11,
        color='black',
        verticalalignment='bottom',
        horizontalalignment='right',
        bbox=dict(boxstyle='round,pad=0.5', facecolor='lightyellow', edgecolor='gray', alpha=0.9)
    )

    # Save and show plot
    plt.tight_layout()
    scatter_path = os.path.join(plot_dir, "regression_actual_vs_predicted.png")
    plt.savefig(scatter_path, dpi=300)
    plt.show()


    print("\n🎉 All models trained, evaluated, and saved successfully!")

if __name__ == "__main__":
    run_training()