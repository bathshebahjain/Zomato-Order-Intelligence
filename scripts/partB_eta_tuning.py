
import os
import json
import hashlib
import numpy as np
import pandas as pd

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import (
    KFold,
    cross_val_score,
    train_test_split,
    ParameterSampler
)
from sklearn.metrics import mean_squared_error
from xgboost import XGBRegressor
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.features import build_features


# Load training data only. Do not load or use test data here.
train = pd.read_csv("data/train_imputed.csv")
y = train["delivery_time_min"]

# Create the required 80:20 training/validation split
train_part, val_part = train_test_split(
    train,
    test_size=0.2,
    random_state=42
)

y_train = train_part["delivery_time_min"]
y_val = val_part["delivery_time_min"]


# Feature builder learns restaurant frequencies during each fit.
# This also ensures that cross-validation folds learn their own counts.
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


# Five-fold cross-validation
cv = KFold(n_splits=5, shuffle=True, random_state=42)


def make_pipeline(model):
    return Pipeline([
        ("features", FeatureBuilder()),
        ("preprocessor", preprocessor),
        ("model", model)
    ])


# SHA-256 hash of the required Part A training file
with open("data/train.csv", "rb") as f:
    data_version = hashlib.sha256(f.read()).hexdigest()

print("Training data SHA-256:", data_version)
print("Training portion:", train_part.shape)
print("Validation portion:", val_part.shape)


# Store every experiment
experiment_rows = []


def run_experiment(run_id, model_name, model, params):
    pipeline = make_pipeline(model)

    # Cross-validation on the training portion only
    scores = cross_val_score(
        pipeline,
        train_part,
        y_train,
        cv=cv,
        scoring="neg_root_mean_squared_error",
        n_jobs=1
    )

    cv_mean = -scores.mean()
    cv_std = scores.std()

    # Fit on training portion and evaluate on validation portion
    pipeline.fit(train_part, y_train)
    val_prediction = pipeline.predict(val_part)

    val_rmse = np.sqrt(
        mean_squared_error(y_val, val_prediction)
    )

    experiment_rows.append({
        "run_id": run_id,
        "model": model_name,
        "data_version": data_version,
        "params_json": json.dumps(params),
        "cv_rmse_mean": cv_mean,
        "cv_rmse_std": cv_std,
        "val_rmse": val_rmse,
        "test_rmse": "",
        "test_mae": "",
        "test_r2": "",
        "notes": "Tuning run; test set not used"
    })

    print(
        run_id,
        "| CV RMSE:", round(cv_mean, 4),
        "| CV SD:", round(cv_std, 4),
        "| Validation RMSE:", round(val_rmse, 4)
    )


# SEARCH 1: Exhaustive Ridge grid
print("\nExhaustive Ridge Grid Search")

ridge_alphas = np.logspace(-4, 2, 8)

for i, alpha in enumerate(ridge_alphas, start=1):
    params = {"alpha": float(alpha)}

    run_experiment(
        f"RIDGE_{i:03d}",
        "Ridge",
        Ridge(alpha=float(alpha)),
        params
    )


# SEARCH 2: Randomised XGBoost search (20 configurations)
print("\nRandomised XGBoost Search")

xgb_parameter_space = {
    "n_estimators": [150, 250, 350],
    "max_depth": [3, 4, 5],
    "learning_rate": [0.03, 0.05, 0.1],
    "subsample": [0.8, 1.0],
    "colsample_bytree": [0.8, 1.0],
    "min_child_weight": [1, 3, 5],
    "reg_lambda": [1, 5, 10]
}

sampled_configs = list(ParameterSampler(
    xgb_parameter_space,
    n_iter=20,
    random_state=42
))

for i, params in enumerate(sampled_configs, start=1):
    model = XGBRegressor(
        objective="reg:squarederror",
        eval_metric="rmse",
        random_state=42,
        n_jobs=2,
        tree_method="hist",
        **params
    )

    run_experiment(
        f"XGB_{i:03d}",
        "XGBoost",
        model,
        params
    )


# Save the experiment log
os.makedirs("experiments", exist_ok=True)

experiment_log = pd.DataFrame(experiment_rows)

columns = [
    "run_id",
    "model",
    "data_version",
    "params_json",
    "cv_rmse_mean",
    "cv_rmse_std",
    "val_rmse",
    "test_rmse",
    "test_mae",
    "test_r2",
    "notes"
]

experiment_log = experiment_log[columns]

experiment_log.to_csv(
    "experiments/experiment_log.csv",
    index=False
)

print("\nTask 6 tuning completed!")
print("Total tuning runs:", len(experiment_log))
print("Experiment log saved successfully!")
print("Test metrics remain empty until final model selection.")
