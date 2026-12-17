import pandas as pd
import numpy as np
import shap

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from xgboost import XGBClassifier

from pathlib import Path
import sys

sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.features import build_features
# Load the prepared datasets
train = pd.read_csv("data/train_imputed.csv")
test = pd.read_csv("data/test_imputed.csv")

# Learn restaurant frequencies from training data only
freq_counts = train["restaurant_id"].value_counts()

# Build leak-free features
X_train = build_features(train, freq_counts)
X_test = build_features(test, freq_counts)

# Define the target
y_train = train["cancelled"]
y_test = test["cancelled"]

print("Training features:", X_train.shape)
print("Testing features:", X_test.shape)
print("Feature preparation completed!")

# Define numerical and categorical features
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

# Preprocess features for the tree-based model
tree_preprocessor = ColumnTransformer(
    transformers=[
        ("numeric", SimpleImputer(strategy="median"), numeric_features),
        ("categorical", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore"))
        ]), categorical_features)
    ]
)

X_train_processed = tree_preprocessor.fit_transform(X_train)
X_test_processed = tree_preprocessor.transform(X_test)

# Calculate class imbalance using training data only
scale_ratio = (y_train == 0).sum() / (y_train == 1).sum()

# Train XGBoost
xgb_model = XGBClassifier(
    n_estimators=300,
    max_depth=4,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    scale_pos_weight=scale_ratio,
    eval_metric="logloss",
    random_state=42,
    n_jobs=2
)

xgb_model.fit(X_train_processed, y_train)

print("XGBoost model training completed!")
print("Training data shape:", X_train_processed.shape)
print("Testing data shape:", X_test_processed.shape)

# Create SHAP TreeExplainer
explainer = shap.TreeExplainer(xgb_model)

# Select three test orders
test_probabilities = xgb_model.predict_proba(X_test_processed)[:, 1]

highest_index = np.argmax(test_probabilities)
lowest_index = np.argmin(test_probabilities)
median_index = np.argsort(test_probabilities)[len(test_probabilities) // 2]

selected_indices = [highest_index, median_index, lowest_index]

print("\nSelected test orders:")
print("Highest risk:", highest_index)
print("Median risk:", median_index)
print("Lowest risk:", lowest_index)

# Calculate SHAP values for the three selected orders
X_selected = X_test_processed[selected_indices]

shap_values = explainer.shap_values(X_selected)

# Get the base value
base_value = float(np.asarray(explainer.expected_value).reshape(-1)[0])

# Get the model's raw output (log-odds, not probability)
raw_outputs = xgb_model.predict(
    X_selected,
    output_margin=True
)

# Verify SHAP additivity for all three orders
for i in range(len(selected_indices)):
    shap_sum = np.sum(shap_values[i])
    reconstructed_output = base_value + shap_sum

    difference = abs(reconstructed_output - raw_outputs[i])

    print(f"\nSelected order {i + 1}")
    print("Base value:", base_value)
    print("SHAP sum:", shap_sum)
    print("Raw model output:", raw_outputs[i])
    print("Absolute difference:", difference)

    assert difference < 1e-4, "SHAP additivity check failed!"

print("\nSHAP additivity verified for all three orders!")

# Calculate global SHAP feature importance
global_shap_values = explainer.shap_values(X_test_processed)

mean_abs_shap = np.abs(global_shap_values).mean(axis=0)

feature_names = tree_preprocessor.get_feature_names_out()

global_importance = pd.DataFrame({
    "feature": feature_names,
    "mean_absolute_shap": mean_abs_shap
})

global_importance = global_importance.sort_values(
    "mean_absolute_shap",
    ascending=False
)

top_five = global_importance.head(5)

print("\nGlobal SHAP Importance – Top Five Features")
print(top_five.to_string(index=False))

# Explain the top three SHAP contributions for each order
for i, order_index in enumerate(selected_indices):

    contributions = pd.DataFrame({
        "feature": feature_names,
        "shap_value": shap_values[i]
    })

    contributions["absolute_shap"] = contributions["shap_value"].abs()

    top_three = contributions.sort_values(
        "absolute_shap",
        ascending=False
    ).head(3)

    print(f"\nOrder {i + 1} – Test index {order_index}")

    for _, row in top_three.iterrows():
        direction = "increases" if row["shap_value"] > 0 else "decreases"

        print(
            f'{row["feature"]}: {row["shap_value"]:.6f} '
            f'({direction} cancellation risk)'
        )

# TASK 15: Save SHAP visualisations

import matplotlib.pyplot as plt

# Create the reports folder
Path("reports").mkdir(parents=True, exist_ok=True)

# Convert processed test features to dense format for plotting
if hasattr(X_test_processed, "toarray"):
    plot_features = X_test_processed.toarray()
else:
    plot_features = np.asarray(X_test_processed)

# 1. Global SHAP summary plot
plt.figure()
shap.summary_plot(
    global_shap_values,
    plot_features,
    feature_names=feature_names,
    max_display=15,
    show=False
)
plt.tight_layout()
plt.savefig(
    "reports/shap_summary.png",
    dpi=300,
    bbox_inches="tight"
)
plt.close()

# 2. Global SHAP feature importance bar plot
plt.figure()
shap.summary_plot(
    global_shap_values,
    plot_features,
    feature_names=feature_names,
    plot_type="bar",
    max_display=15,
    show=False
)
plt.tight_layout()
plt.savefig(
    "reports/shap_feature_importance.png",
    dpi=300,
    bbox_inches="tight"
)
plt.close()

# 3. Individual waterfall plots for three selected orders
for i, order_index in enumerate(selected_indices):

    order_features = plot_features[order_index]

    explanation = shap.Explanation(
        values=shap_values[i],
        base_values=base_value,
        data=order_features,
        feature_names=feature_names
    )

    plt.figure()
    shap.plots.waterfall(
        explanation,
        max_display=10,
        show=False
    )

    plt.tight_layout()

    plot_names = [
        "highest_risk",
        "median_risk",
        "lowest_risk"
    ]

    plt.savefig(
        f"reports/shap_waterfall_{plot_names[i]}.png",
        dpi=300,
        bbox_inches="tight"
    )
    plt.close()

print("\nTask 15: SHAP visualisations saved successfully!")



# TASK 16: Save the complete cancellation-risk pipeline

import joblib
from src.pipeline_features import FeatureBuilder

# Keep the target separate from the input features
X_train_raw = train.drop(columns=["cancelled"])
y_train = train["cancelled"]

# Calculate the class imbalance ratio
scale_ratio = (y_train == 0).sum() / (y_train == 1).sum()

# Build one complete pipeline
cancel_pipeline = Pipeline([
    ("build_features", FeatureBuilder()),
    ("preprocessor", tree_preprocessor),
    ("model", XGBClassifier(
        n_estimators=300,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=scale_ratio,
        eval_metric="logloss",
        random_state=42,
        n_jobs=2
    ))
])

# Train the complete pipeline
cancel_pipeline.fit(X_train_raw, y_train)

# Create the models folder if it does not exist
Path("models").mkdir(parents=True, exist_ok=True)

# Save the pipeline
model_path = Path("models/cancel_pipeline.joblib")
joblib.dump(cancel_pipeline, model_path)

# Check the saved file size
file_size_mb = model_path.stat().st_size / (1024 * 1024)

print("\nTask 16: Model packaging")
print("Saved file:", model_path)
print(f"File size: {file_size_mb:.2f} MB")
print("Within 25 MB limit:", file_size_mb < 25)
