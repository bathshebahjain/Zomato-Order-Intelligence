
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))

import json
import hashlib
import joblib
import numpy as np
import pandas as pd

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score
)
from xgboost import XGBRegressor

from src.features import build_features


# Load the training and test datasets
train = pd.read_csv("data/train_imputed.csv")
test = pd.read_csv("data/test_imputed.csv")

y_train = train["delivery_time_min"]
y_test = test["delivery_time_min"]


# Select the best configuration using validation RMSE only
log = pd.read_csv("experiments/experiment_log.csv")

xgb_log = log[log["model"] == "XGBoost"].copy()
best_row = xgb_log.loc[xgb_log["val_rmse"].idxmin()]
best_params = json.loads(best_row["params_json"])

print("Selected experiment:", best_row["run_id"])
print("Selected validation RMSE:", round(best_row["val_rmse"], 4))
print("Selected parameters:", best_params)


# Feature builder learns frequencies from the training data
class FeatureBuilder(BaseEstimator, TransformerMixin):

    def fit(self, X, y=None):
        self.freq_counts_ = X["restaurant_id"].value_counts()
        return self

    def transform(self, X):
        return build_features(X, self.freq_counts_)


numeric_features = [
    "distance_km",
    "order_value_inr",
    "items",
    "hour_sin",
    "hour_cos",
    "day_sin",
    "day_cos",
    "peak_hour",
    "restaurant_frequency",
    "distance_rain_interaction"
]

categorical_features = [
    "city",
    "weather",
    "payment_mode",
    "promo_used",
    "cuisine",
    "distance_band"
]

numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(
        drop="first",
        handle_unknown="ignore"
    ))
])

preprocessor = ColumnTransformer([
    ("numeric", numeric_pipeline, numeric_features),
    ("categorical", categorical_pipeline, categorical_features)
])


# Build the selected XGBoost model
final_model = Pipeline([
    ("features", FeatureBuilder()),
    ("preprocessor", preprocessor),
    ("model", XGBRegressor(
        objective="reg:squarederror",
        eval_metric="rmse",
        random_state=42,
        n_jobs=2,
        tree_method="hist",
        **best_params
    ))
])


# Fit on the complete training dataset
final_model.fit(train, y_train)

# Evaluate on the test dataset for final reporting
predictions = final_model.predict(test)
residuals = y_test.to_numpy() - predictions

test_rmse = np.sqrt(mean_squared_error(y_test, predictions))
test_mae = mean_absolute_error(y_test, predictions)
test_r2 = r2_score(y_test, predictions)

print("\nFinal Test Results")
print("Test RMSE:", round(test_rmse, 4), "minutes")
print("Test MAE:", round(test_mae, 4), "minutes")
print("Test R-squared:", round(test_r2, 4))
print("Residual mean:", round(residuals.mean(), 4), "minutes")
print("Residual standard deviation:", round(
    residuals.std(ddof=1), 4
), "minutes")


# Prepare segment analysis
analysis = test.copy()
analysis["actual_delivery_time"] = y_test.to_numpy()
analysis["predicted_delivery_time"] = predictions
analysis["residual"] = residuals

# Identify missing distances from the original, non-imputed test data
original_test = pd.read_csv("data/test.csv")

analysis["distance_missing"] = (
    original_test["distance_km"].isna().to_numpy()
)

# RMSE and residual statistics by city
city_rows = []

for city, group in analysis.groupby("city"):
    city_rows.append({
        "segment": city,
        "orders": len(group),
        "RMSE": np.sqrt(
            mean_squared_error(
                group["actual_delivery_time"],
                group["predicted_delivery_time"]
            )
        ),
        "residual_mean": group["residual"].mean(),
        "residual_std": group["residual"].std()
    })

city_table = pd.DataFrame(city_rows)


# Distance bands: short <=3 km, medium >3 to 7 km,
# long >7 km. Missing distances are reported separately.
analysis["distance_band"] = pd.cut(
    analysis["distance_km"],
    bins=[-np.inf, 3, 7, np.inf],
    labels=["short", "medium", "long"]
)

distance_rows = []

for band in ["short", "medium", "long"]:
    group = analysis[analysis["distance_band"] == band]

    if len(group) > 0:
        distance_rows.append({
            "segment": band,
            "orders": len(group),
            "RMSE": np.sqrt(
                mean_squared_error(
                    group["actual_delivery_time"],
                    group["predicted_delivery_time"]
                )
            ),
            "residual_mean": group["residual"].mean(),
            "residual_std": group["residual"].std()
        })


# Missing-distance orders
missing_group = analysis[analysis["distance_missing"]]

if len(missing_group) > 0:
    distance_rows.append({
        "segment": "distance missing",
        "orders": len(missing_group),
        "RMSE": np.sqrt(
            mean_squared_error(
                missing_group["actual_delivery_time"],
                missing_group["predicted_delivery_time"]
            )
        ),
        "residual_mean": missing_group["residual"].mean(),
        "residual_std": missing_group["residual"].std()
    })

distance_table = pd.DataFrame(distance_rows)


print("\nTest RMSE and Residual Statistics by City")
print(city_table.round(4).to_string(index=False))

print("\nTest RMSE and Residual Statistics by Distance Band")
print(distance_table.round(4).to_string(index=False))


# Save prediction details
analysis.to_csv(
    "data/eta_test_predictions.csv",
    index=False
)

# Save Task 7 report
Path("reports").mkdir(exist_ok=True)

with open(
    "reports/partB_eta_model.md",
    "a",
    encoding="utf-8"
) as file:
    file.write("\n\n## Task 7: Residual and Segment Analysis\n\n")
    file.write(f"- Final test RMSE: {test_rmse:.4f} minutes\n")
    file.write(f"- Final test MAE: {test_mae:.4f} minutes\n")
    file.write(f"- Final test R-squared: {test_r2:.4f}\n")
    file.write(f"- Residual mean: {residuals.mean():.4f} minutes\n")
    file.write(
        f"- Residual standard deviation: "
        f"{residuals.std(ddof=1):.4f} minutes\n\n"
    )
    file.write("### Results by City\n\n")
    file.write(city_table.round(4).to_markdown(index=False))
    file.write("\n\n### Results by Distance Band\n\n")
    file.write(distance_table.round(4).to_markdown(index=False))
    file.write(
        "\n\nDistance bands use short (<=3 km), medium (>3 to 7 km), "
        "and long (>7 km). Orders with missing distance are reported "
        "separately and excluded from the three distance bands.\n"
    )

# Add the one final evaluation row to the experiment log
data_hash = hashlib.sha256(
    Path("data/train.csv").read_bytes()
).hexdigest()

final_row = {
    "run_id": "FINAL",
    "model": "XGBoost",
    "data_version": data_hash,
    "params_json": json.dumps(best_params),
    "cv_rmse_mean": best_row["cv_rmse_mean"],
    "cv_rmse_std": best_row["cv_rmse_std"],
    "val_rmse": best_row["val_rmse"],
    "test_rmse": test_rmse,
    "test_mae": test_mae,
    "test_r2": test_r2,
    "notes": "Final selected model; test evaluated once"
}

# Remove any previous FINAL row before adding the latest one
log = log[log["run_id"] != "FINAL"].copy()

# Add exactly one final evaluation row
updated_log = pd.concat(
    [log, pd.DataFrame([final_row])],
    ignore_index=True
)

updated_log.to_csv(
    "experiments/experiment_log.csv",
    index=False
)

print("\nTask 7 report and experiment log updated successfully!")
print("Missing-distance orders:", len(missing_group))
# Task 8: Save final ETA model and metadata

Path("models").mkdir(exist_ok=True)

# Save trained pipeline
joblib.dump(final_model, "models/eta_pipeline.joblib")

# Create metadata
metadata = {
    "model_name": "XGBoost ETA Regression",
    "selected_experiment": str(best_row["run_id"]),
    "target": "delivery_time_min",
    "validation_rmse": float(best_row["val_rmse"]),
    "test_rmse": float(test_rmse),
    "test_mae": float(test_mae),
    "test_r2": float(test_r2),
    "training_data_sha256": data_hash,
    "features": numeric_features + categorical_features
}

with open("models/eta_model_metadata.json", "w") as f:
    json.dump(metadata, f, indent=4)

# Verify the saved model can be loaded
loaded_model = joblib.load("models/eta_pipeline.joblib")
sample_predictions = loaded_model.predict(test.head(5))

print("\nTask 8: Model Packaging")
print("Saved model: models/eta_pipeline.joblib")
print("Metadata: models/eta_model_metadata.json")
print("Loaded model successfully!")
print("Sample predictions:", sample_predictions)
