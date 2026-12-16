
import pandas as pd
import numpy as np
from sklearn.metrics import mean_squared_error
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, FunctionTransformer
from sklearn.impute import SimpleImputer
from scipy import sparse
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsRegressor
from sklearn.model_selection import KFold, cross_val_score
from sklearn.linear_model import Ridge, Lasso, ElasticNet
from sklearn.model_selection import GridSearchCV
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score
from sklearn.inspection import permutation_importance
from xgboost import XGBRegressor

# Load the prepared datasets
train = pd.read_csv("data/train_imputed.csv")
test = pd.read_csv("data/test_imputed.csv")

# Define the target variable
y_train = train["delivery_time_min"]
y_test = test["delivery_time_min"]

# Baseline: predict training mean for every test order
baseline_prediction = np.full(len(test), y_train.mean())

# Calculate baseline RMSE
baseline_rmse = np.sqrt(
    mean_squared_error(y_test, baseline_prediction)
)

print("Problem type: Regression")
print("Target: delivery_time_min")
print("Baseline prediction:", round(y_train.mean(), 2), "minutes")
print("Baseline test RMSE:", round(baseline_rmse, 2), "minutes")

# Save baseline results
with open("reports/partB_eta_model.md", "w", encoding="utf-8") as file:
    file.write("# Part B - Delivery Time Regression\n\n")
    file.write("## Task 1: Problem Framing\n\n")
    file.write("- Target: `delivery_time_min`\n")
    file.write("- Problem type: Regression\n")
    file.write("- Success metric: RMSE in minutes\n")
    file.write("- Baseline: Training-set mean delivery time\n")
    file.write("- Success criterion: At least 30% RMSE reduction\n\n")
    file.write("## Baseline Result\n\n")
    file.write(f"- Baseline prediction: {y_train.mean():.2f} minutes\n")
    file.write(f"- Baseline test RMSE: {baseline_rmse:.2f} minutes\n")

print("Task 1 report saved successfully!")

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.features import build_features

# Learn restaurant frequencies from training data only
freq_counts = train["restaurant_id"].value_counts()

# Build features for training and testing data
X_train = build_features(train, freq_counts)
X_test = build_features(test, freq_counts)

# Check feature dimensions
print("\nTask 2: Feature Engineering")
print("Training features:", X_train.shape)
print("Testing features:", X_test.shape)
print("Feature columns:", X_train.columns.tolist())

# Check for leakage
forbidden_columns = [
    "delivery_time_min",
    "cancelled",
    "refund_issued",
    "prep_time_min",
    "rider_load"
]

assert not any(
    col in X_train.columns for col in forbidden_columns
)

assert list(X_train.columns) == list(X_test.columns)

print("Leakage check passed!")
print("Training-only frequency encoding verified.")

# Task 2: Preprocessing pipeline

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

feature_pipeline = Pipeline([
    ("features", FunctionTransformer(
        build_features,
        kw_args={"freq_counts": freq_counts},
        validate=False
    )),
    ("preprocessor", preprocessor)
])

# Fit only on training data
X_train_processed = feature_pipeline.fit_transform(train)

# Transform test data without fitting again
X_test_processed = feature_pipeline.transform(test)

# Check matrix dimensions and rank
if sparse.issparse(X_train_processed):
    rank_matrix = X_train_processed.toarray()
else:
    rank_matrix = X_train_processed

matrix_rank = np.linalg.matrix_rank(rank_matrix)
number_of_columns = rank_matrix.shape[1]

print("\nTask 2: Preprocessing Pipeline")
print("Processed training shape:", X_train_processed.shape)
print("Processed testing shape:", X_test_processed.shape)
print("Matrix rank:", matrix_rank)
print("Number of columns:", number_of_columns)
print("Full column rank:", matrix_rank == number_of_columns)

assert matrix_rank == number_of_columns, (
    "The processed training matrix is not full column rank."
)

print("Task 2 preprocessing and rank check completed!")

# Task 3: Linear Regression and KNN

# Five-fold cross-validation
cv = KFold(n_splits=5, shuffle=True, random_state=42)

# Linear Regression pipeline
linear_pipeline = Pipeline([
    ("features", FunctionTransformer(
        build_features,
        kw_args={"freq_counts": freq_counts},
        validate=False
    )),
    ("preprocessor", preprocessor),
    ("model", LinearRegression())
])

# Cross-validated Linear Regression RMSE
linear_scores = cross_val_score(
    linear_pipeline,
    train,
    y_train,
    cv=cv,
    scoring="neg_root_mean_squared_error"
)

linear_rmse = -linear_scores.mean()

print("\nTask 3: Linear Regression")
print("Mean cross-validation RMSE:", round(linear_rmse, 3))

# KNN: test odd k values from 3 to 31
knn_results = []

for k in range(3, 32, 2):
    knn_pipeline = Pipeline([
        ("features", FunctionTransformer(
            build_features,
            kw_args={"freq_counts": freq_counts},
            validate=False
        )),
        ("preprocessor", preprocessor),
        ("model", KNeighborsRegressor(n_neighbors=k))
    ])

    scores = cross_val_score(
        knn_pipeline,
        train,
        y_train,
        cv=cv,
        scoring="neg_root_mean_squared_error"
    )

    knn_results.append({
        "k": k,
        "mean_cv_rmse": -scores.mean()
    })

knn_table = pd.DataFrame(knn_results)
best_k = int(
    knn_table.loc[knn_table["mean_cv_rmse"].idxmin(), "k"]
)

print("\nKNN Cross-validation Results")
print(knn_table.to_string(index=False))
print("Best k:", best_k)

# Fit linear model on the complete training dataset
linear_pipeline.fit(train, y_train)

# Extract feature names and coefficients
feature_names = (
    linear_pipeline.named_steps["preprocessor"]
    .get_feature_names_out()
)

coefficients = linear_pipeline.named_steps["model"].coef_

coefficient_table = pd.DataFrame({
    "feature": feature_names,
    "coefficient": coefficients
})

coefficient_table["absolute_coefficient"] = (
    coefficient_table["coefficient"].abs()
)

top_coefficients = coefficient_table.sort_values(
    "absolute_coefficient",
    ascending=False
).head(3)

print("\nThree Largest Linear Coefficients")
print(top_coefficients[["feature", "coefficient"]].to_string(index=False))

# Task 4: Regularisation

alpha_values = np.logspace(-4, 2, 8)

regularisation_models = {
    "Ridge": Ridge(),
    "Lasso": Lasso(max_iter=10000),
    "ElasticNet": ElasticNet(max_iter=10000)
}

regularisation_results = []

for model_name, model in regularisation_models.items():

    model_pipeline = Pipeline([
        ("features", FunctionTransformer(
            build_features,
            kw_args={"freq_counts": freq_counts},
            validate=False
        )),
        ("preprocessor", preprocessor),
        ("model", model)
    ])

    search = GridSearchCV(
        model_pipeline,
        param_grid={"model__alpha": alpha_values},
        scoring="neg_root_mean_squared_error",
        cv=cv,
        n_jobs=-1
    )

    search.fit(train, y_train)

    best_model = search.best_estimator_
    coefficients = best_model.named_steps["model"].coef_

    zero_count = int(np.sum(np.isclose(coefficients, 0)))

    regularisation_results.append({
        "Model": model_name,
        "Best Alpha": search.best_params_["model__alpha"],
        "CV RMSE": -search.best_score_,
        "Zero Coefficients": zero_count
    })

    print(f"\n{model_name} Results")
    print("Best alpha:", search.best_params_["model__alpha"])
    print("Best CV RMSE:", round(-search.best_score_, 4))
    print("Zero coefficients:", zero_count)

    if model_name == "Lasso":
        feature_names = (
            best_model.named_steps["preprocessor"]
            .get_feature_names_out()
        )

        zero_features = feature_names[
            np.isclose(coefficients, 0)
        ]

        print("Features with zero coefficients:")
        print(list(zero_features))

regularisation_table = pd.DataFrame(regularisation_results)

print("\nRegularisation Comparison")
print(regularisation_table.to_string(index=False))


# Task 5: Tree Ensembles

# Create one 80:20 validation split from the training data
train_part, val_part = train_test_split(
    train,
    test_size=0.2,
    random_state=42
)

y_train_part = train_part["delivery_time_min"]
y_val = val_part["delivery_time_min"]

# Learn frequency counts from the 80% training portion only
task5_freq_counts = train_part["restaurant_id"].value_counts()

# Build features for both portions
X_train_part = build_features(train_part, task5_freq_counts)
X_val = build_features(val_part, task5_freq_counts)

# Fit preprocessing only on the 80% portion
task5_preprocessor = preprocessor

X_train_part_processed = task5_preprocessor.fit_transform(
    X_train_part
)

X_val_processed = task5_preprocessor.transform(X_val)

# Random Forest with out-of-bag scoring
rf_model = RandomForestRegressor(
    n_estimators=300,
    oob_score=True,
    random_state=42,
    n_jobs=-1
)

rf_model.fit(X_train_part_processed, y_train_part)

rf_oob_r2 = rf_model.oob_score_
rf_val_r2 = r2_score(
    y_val,
    rf_model.predict(X_val_processed)
)

print("\nTask 5: Random Forest")
print("OOB R-squared:", round(rf_oob_r2, 4))
print("Validation R-squared:", round(rf_val_r2, 4))

# Impurity-based feature importance
feature_names = task5_preprocessor.get_feature_names_out()

impurity_importance = pd.DataFrame({
    "feature": feature_names,
    "importance": rf_model.feature_importances_
}).sort_values("importance", ascending=False)

print("\nTop 5 Impurity-Based Importances")
print(impurity_importance.head(5).to_string(index=False))

# Permutation importance on the validation portion
permutation = permutation_importance(
    rf_model,
    X_val_processed,
    y_val,
    n_repeats=5,
    random_state=42,
    scoring="r2",
    n_jobs=-1
)

permutation_table = pd.DataFrame({
    "feature": feature_names,
    "importance": permutation.importances_mean
}).sort_values("importance", ascending=False)

print("\nTop 5 Permutation Importances")
print(permutation_table.head(5).to_string(index=False))

# XGBoost with early stopping on the same validation split
xgb_model = XGBRegressor(
    n_estimators=1000,
    learning_rate=0.05,
    max_depth=5,
    subsample=0.8,
    colsample_bytree=0.8,
    objective="reg:squarederror",
    eval_metric="rmse",
    early_stopping_rounds=30,
    random_state=42,
    n_jobs=-1
)

xgb_model.fit(
    X_train_part_processed,
    y_train_part,
    eval_set=[(X_val_processed, y_val)],
    verbose=False
)

xgb_best_iteration = xgb_model.best_iteration
xgb_val_prediction = xgb_model.predict(X_val_processed)

xgb_val_rmse = np.sqrt(
    mean_squared_error(y_val, xgb_val_prediction)
)

print("\nXGBoost Results")
print("Best iteration:", xgb_best_iteration)
print("Validation RMSE:", round(xgb_val_rmse, 4))
print("Validation R-squared:", round(
    r2_score(y_val, xgb_val_prediction), 4
))

# Append Task 5 results to the report
with open("reports/partB_eta_model.md", "a", encoding="utf-8") as file:
    file.write("\n## Task 5: Tree Ensembles\n\n")
    file.write(f"- Random Forest OOB R-squared: {rf_oob_r2:.4f}\n")
    file.write(f"- Random Forest validation R-squared: {rf_val_r2:.4f}\n")
    file.write(f"- XGBoost best iteration: {xgb_best_iteration}\n")
    file.write(f"- XGBoost validation RMSE: {xgb_val_rmse:.4f}\n\n")
    file.write("### Top 5 Impurity-Based Importances\n\n")
    file.write(impurity_importance.head(5).to_markdown(index=False))
    file.write("\n\n### Top 5 Permutation Importances\n\n")
    file.write(permutation_table.head(5).to_markdown(index=False))
    file.write(
        "\n\nImpurity importance measures how much a feature reduces "
        "impurity in the trees, whereas permutation importance measures "
        "the reduction in validation performance when a feature is shuffled. "
        "They may disagree because correlated features can share predictive "
        "information and tree impurity can favour certain feature types.\n"
    )

print("\nTask 5 results saved successfully!")



