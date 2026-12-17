
import pandas as pd
from pathlib import Path
import numpy as np

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.metrics import (
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score
)
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import StratifiedKFold, cross_validate, cross_val_predict
from sklearn.metrics import make_scorer, precision_score, recall_score, f1_score
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.metrics import average_precision_score, roc_auc_score

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.features import build_features

# Load the prepared training and test datasets
train = pd.read_csv("data/train_imputed.csv")
test = pd.read_csv("data/test_imputed.csv")

# Define the positive class
positive_class = 1

# Calculate class counts and rates
for name, data in [("Training", train), ("Test", test)]:
    counts = data["cancelled"].value_counts().reindex(
        [0, 1], fill_value=0
    )

    total = len(data)
    positive_rate = counts[1] / total

    # No-skill classifier predicts every order as not cancelled
    baseline_accuracy = counts[0] / total

    # No-skill PR-AUC equals the positive-class prevalence
    baseline_pr_auc = positive_rate

    print(f"\n{name} Dataset")
    print("Total orders:", total)
    print("Not cancelled (0):", counts[0])
    print("Cancelled (1):", counts[1])
    print("Cancellation rate:", round(positive_rate * 100, 2), "%")
    print("No-skill accuracy:", round(baseline_accuracy, 4))
    print("No-skill PR-AUC:", round(baseline_pr_auc, 4))

# Save Task 9 report
Path("reports").mkdir(exist_ok=True)

with open(
    "reports/partB_cancel_risk.md",
    "w",
    encoding="utf-8"
) as file:
    file.write("# Part B – Cancellation Risk Classification\n\n")
    file.write("## Task 9: Framing and Imbalance Diagnostics\n\n")
    file.write("- Positive class: `cancelled = 1` (cancelled order).\n")
    file.write("- Negative class: `cancelled = 0` (not cancelled).\n\n")

    for name, data in [("Training", train), ("Test", test)]:
        counts = data["cancelled"].value_counts().reindex(
            [0, 1], fill_value=0
        )
        total = len(data)
        rate = counts[1] / total

        file.write(f"### {name} Dataset\n\n")
        file.write(f"- Total orders: {total}\n")
        file.write(f"- Not cancelled: {counts[0]}\n")
        file.write(f"- Cancelled: {counts[1]}\n")
        file.write(f"- Cancellation rate: {rate:.4%}\n")
        file.write(f"- No-skill accuracy: {counts[0] / total:.4f}\n")
        file.write(f"- No-skill PR-AUC: {rate:.4f}\n\n")

print("\nTask 9 report saved successfully!")

# Task 10: Leakage Audit with Evidence

# Learn restaurant frequencies from training data only
freq_counts = train["restaurant_id"].value_counts()

# Build the normal leak-free feature set
X_train = build_features(train, freq_counts)
X_test = build_features(test, freq_counts)

# Deliberately add unavailable columns for the leakage experiment
X_train_leaky = X_train.copy()
X_test_leaky = X_test.copy()

X_train_leaky["delivery_time_min"] = train["delivery_time_min"]
X_test_leaky["delivery_time_min"] = test["delivery_time_min"]

X_train_leaky["refund_issued"] = train["refund_issued"]
X_test_leaky["refund_issued"] = test["refund_issued"]

numeric_features_leaky = [
    "distance_km",
    "order_value_inr",
    "items",
    "hour_sin",
    "hour_cos",
    "day_sin",
    "day_cos",
    "peak_hour",
    "restaurant_frequency",
    "distance_rain_interaction",
    "delivery_time_min",
    "refund_issued"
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

leaky_preprocessor = ColumnTransformer([
    ("numeric", numeric_pipeline, numeric_features_leaky),
    ("categorical", categorical_pipeline, categorical_features)
])

leaky_model = Pipeline([
    ("preprocessor", leaky_preprocessor),
    ("classifier", LogisticRegression(max_iter=1000))
])

# Train the deliberately leaky diagnostic model
leaky_model.fit(X_train_leaky, train["cancelled"])

leaky_probabilities = leaky_model.predict_proba(
    X_test_leaky
)[:, 1]

leaky_roc_auc = roc_auc_score(
    test["cancelled"],
    leaky_probabilities
)

print("\nTask 10: Leakage Audit")
print("Leaky test ROC-AUC:", round(leaky_roc_auc, 4))

# Explain the leakage and record availability decisions
leakage_register = pd.DataFrame([
    {
        "column": "delivery_time_min",
        "reason": "Actual delivery duration is known only after delivery.",
        "order_time_decision": "Exclude"
    },
    {
        "column": "refund_issued",
        "reason": "Refund status is determined after an order outcome.",
        "order_time_decision": "Exclude"
    },
    {
        "column": "prep_time_min",
        "reason": "Availability at the time of order is not established.",
        "order_time_decision": "Exclude"
    },
    {
        "column": "rider_load",
        "reason": "Availability at the time of order is not established.",
        "order_time_decision": "Exclude"
    }
])

print("\nLeakage Register")
print(leakage_register.to_string(index=False))

# Append Task 10 evidence to the report
with open(
    "reports/partB_cancel_risk.md",
    "a",
    encoding="utf-8"
) as file:
    file.write("\n## Task 10: Leakage Audit with Evidence\n\n")
    file.write(
        f"- Deliberately leaky test ROC-AUC: {leaky_roc_auc:.4f}\n\n"
    )
    file.write(
        "The actual delivery duration is unavailable at order time, "
        "because it is observed only after delivery. Refund status is "
        "also determined after the order outcome, so both columns "
        "must be excluded from a genuine order-time prediction model.\n\n"
    )
    file.write("### Leakage Register\n\n")
    file.write(leakage_register.to_markdown(index=False))
    file.write(
        "\n\nAccuracy can be misleading because the majority class "
        "dominates the dataset, allowing a model to achieve high "
        "accuracy while missing cancelled orders. ROC-AUC evaluates "
        "ranking across thresholds but can hide poor performance on "
        "the rare positive class, so precision-recall AUC is preferred.\n"
    )

print("\nTask 10 leakage audit saved successfully!")



# Task 11: Logistic Regression

# Use only leak-free features
freq_counts = train["restaurant_id"].value_counts()

X_train = build_features(train, freq_counts)
X_test = build_features(test, freq_counts)

y_train = train["cancelled"]
y_test = test["cancelled"]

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

logistic_preprocessor = ColumnTransformer([
    ("numeric", numeric_pipeline, numeric_features),
    ("categorical", categorical_pipeline, categorical_features)
])


def evaluate_logistic_model(model_name, class_weight=None):

    model = Pipeline([
        ("preprocessor", logistic_preprocessor),
        ("classifier", LogisticRegression(
            max_iter=2000,
            class_weight=class_weight,
            random_state=42
        ))
    ])

    model.fit(X_train, y_train)

    probabilities = model.predict_proba(X_test)[:, 1]
    predictions = (probabilities >= 0.5).astype(int)

    # Confusion matrix
    cm = confusion_matrix(y_test, predictions, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()

    # Library metrics
    precision = precision_score(
        y_test, predictions, zero_division=0
    )
    recall = recall_score(
        y_test, predictions, zero_division=0
    )
    f1 = f1_score(
        y_test, predictions, zero_division=0
    )

    # Manual calculations from confusion matrix
    manual_precision = tp / (tp + fp) if (tp + fp) else 0
    manual_recall = tp / (tp + fn) if (tp + fn) else 0

    manual_f1 = (
        2 * manual_precision * manual_recall /
        (manual_precision + manual_recall)
        if (manual_precision + manual_recall) else 0
    )

    print(f"\n{model_name}")
    print("Confusion matrix:")
    print(cm)

    print("True negatives:", tn)
    print("False positives:", fp)
    print("False negatives:", fn)
    print("True positives:", tp)

    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("F1-score:", round(f1, 4))

    print("\nManual verification")
    print("Manual precision:", round(manual_precision, 4))
    print("Manual recall:", round(manual_recall, 4))
    print("Manual F1:", round(manual_f1, 4))

    assert np.isclose(precision, manual_precision)
    assert np.isclose(recall, manual_recall)
    assert np.isclose(f1, manual_f1)

    print("Manual and library metrics match!")

    return model, probabilities, predictions, {
        "model": model_name,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "true_negatives": tn,
        "false_positives": fp,
        "false_negatives": fn,
        "true_positives": tp
    }


# Model 1: Standard Logistic Regression
baseline_model, baseline_prob, baseline_pred, baseline_metrics = (
    evaluate_logistic_model(
        "Logistic Regression – Default",
        class_weight=None
    )
)


# Show predictions and probabilities for five test orders
five_order_results = pd.DataFrame({
    "Actual Class": y_test.iloc[:5].to_numpy(),
    "Predicted Class": baseline_pred[:5],
    "Cancellation Probability": baseline_prob[:5]
})

print("\nFirst Five Test Orders")
print(five_order_results.round(4).to_string(index=False))


# Model 2: Class weights inversely proportional to class frequency
class_weights = {
    0: len(y_train) / (2 * (y_train == 0).sum()),
    1: len(y_train) / (2 * (y_train == 1).sum())
}

print("\nCalculated Class Weights:", class_weights)

weighted_model, weighted_prob, weighted_pred, weighted_metrics = (
    evaluate_logistic_model(
        "Logistic Regression – Balanced Class Weights",
        class_weight=class_weights
    )
)


# Compare both models
logistic_comparison = pd.DataFrame([
    baseline_metrics,
    weighted_metrics
])

print("\nLogistic Regression Comparison")
print(logistic_comparison.round(4).to_string(index=False))


# Append Task 11 results to the report
with open(
    "reports/partB_cancel_risk.md",
    "a",
    encoding="utf-8"
) as file:
    file.write("\n## Task 11: Logistic Regression\n\n")
    file.write("### Default Logistic Regression\n\n")
    file.write(
        pd.DataFrame([baseline_metrics]).round(4).to_markdown(index=False)
    )
    file.write("\n\n### Class-Weighted Logistic Regression\n\n")
    file.write(
        pd.DataFrame([weighted_metrics]).round(4).to_markdown(index=False)
    )
    file.write("\n\n### First Five Test Orders\n\n")
    file.write(five_order_results.round(4).to_markdown(index=False))
    file.write(
        "\n\nThe class-weighted model assigns greater importance to "
        "the minority cancellation class. Precision, recall and F1 "
        "were calculated from the confusion matrix and verified "
        "against the scikit-learn metrics.\n"
    )

print("\nTask 11 results saved successfully!")


# Task 12: Compare Imbalance-Handling Approaches

# A fold-aware feature builder prevents frequency information
# from leaking from validation folds into training folds.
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

task12_preprocessor = ColumnTransformer([
    ("numeric", numeric_pipeline, numeric_features),
    ("categorical", categorical_pipeline, categorical_features)
])


# Stratified five-fold cross-validation
task12_cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

# Training class ratio for XGBoost
negative_count = (train["cancelled"] == 0).sum()
positive_count = (train["cancelled"] == 1).sum()
scale_ratio = negative_count / positive_count

print("\nTask 12: Imbalance Comparison")
print("Training negative-to-positive ratio:", round(scale_ratio, 4))


def make_task12_pipeline(classifier, use_smote=False):

    steps = [
        ("features", FeatureBuilder()),
        ("preprocessor", task12_preprocessor)
    ]

    # SMOTE runs only on each training fold inside this pipeline.
    if use_smote:
        steps.append(("sampler", SMOTE(random_state=42)))

    steps.append(("classifier", classifier))

    return ImbPipeline(steps)


# Five approaches
task12_models = {
    "Default Logistic Regression": make_task12_pipeline(
        LogisticRegression(max_iter=2000, random_state=42)
    ),

    "Class-Weighted Logistic Regression": make_task12_pipeline(
        LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=42
        )
    ),

    "SMOTE Logistic Regression": make_task12_pipeline(
        LogisticRegression(max_iter=2000, random_state=42),
        use_smote=True
    ),

    "Class-Weighted Random Forest": make_task12_pipeline(
        RandomForestClassifier(
            n_estimators=300,
            class_weight="balanced_subsample",
            random_state=42,
            n_jobs=-1
        )
    ),

    "Weighted XGBoost": make_task12_pipeline(
        XGBClassifier(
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
    )
}


# Evaluation metrics

task12_scoring = {
    "precision": make_scorer(
        precision_score, zero_division=0
    ),
    "recall": make_scorer(
        recall_score, zero_division=0
    ),
    "f1": make_scorer(
        f1_score, zero_division=0
    ),
    "pr_auc": "average_precision",
    "roc_auc": "roc_auc"
}


task12_results = []

for model_name, model_pipeline in task12_models.items():

    print("\nEvaluating:", model_name)

    scores = cross_validate(
        model_pipeline,
        train,
        train["cancelled"],
        cv=task12_cv,
        scoring=task12_scoring,
        n_jobs=1,
        error_score="raise"
    )

    result = {
        "model": model_name,
        "precision_mean": scores["test_precision"].mean(),
        "recall_mean": scores["test_recall"].mean(),
        "f1_mean": scores["test_f1"].mean(),
        "pr_auc_mean": scores["test_pr_auc"].mean(),
        "pr_auc_std": scores["test_pr_auc"].std(),
        "roc_auc_mean": scores["test_roc_auc"].mean()
    }

    task12_results.append(result)

    print("Mean precision:", round(result["precision_mean"], 4))
    print("Mean recall:", round(result["recall_mean"], 4))
    print("Mean F1:", round(result["f1_mean"], 4))
    print("Mean PR-AUC:", round(result["pr_auc_mean"], 4))
    print("PR-AUC standard deviation:", round(result["pr_auc_std"], 4))


# Compare and select by mean PR-AUC
task12_table = pd.DataFrame(task12_results)

task12_table = task12_table.sort_values(
    "pr_auc_mean",
    ascending=False
).reset_index(drop=True)

best_task12_model = task12_table.iloc[0]["model"]

print("\nTask 12 Comparison – Ranked by Mean PR-AUC")
print(task12_table.round(4).to_string(index=False))

print("\nBest approach by mean PR-AUC:", best_task12_model)


# Save Task 12 results
task12_table.to_csv(
    "reports/task12_imbalance_comparison.csv",
    index=False
)

with open(
    "reports/partB_cancel_risk.md",
    "a",
    encoding="utf-8"
) as file:
    file.write("\n\n## Task 12: Imbalance-Handling Comparison\n\n")
    file.write(
        "Five approaches were compared using stratified five-fold "
        "cross-validation. SMOTE was applied inside each training "
        "fold only. The test set was not used for model selection.\n\n"
    )
    file.write(task12_table.round(4).to_markdown(index=False))
    file.write(
        f"\n\nBest approach by mean PR-AUC: **{best_task12_model}**.\n"
    )

print("\nTask 12 results saved successfully!")


# Task 13: Interpretable Decision Tree and Pruning

print("\nTask 13: Decision Tree and Pruning")

# Use the leak-free features prepared in Task 11
# X_train, X_test, y_train and y_test are already defined.

tree_preprocessor = ColumnTransformer([
    ("numeric",
     Pipeline([
         ("imputer", SimpleImputer(strategy="median"))
     ]),
     numeric_features),

    ("categorical",
     Pipeline([
         ("imputer", SimpleImputer(strategy="most_frequent")),
         ("encoder", OneHotEncoder(
             drop="first",
             handle_unknown="ignore"
         ))
     ]),
     categorical_features)
])


# Model 1: Unpruned Decision Tree
unpruned_tree = Pipeline([
    ("preprocessor", tree_preprocessor),
    ("classifier", DecisionTreeClassifier(
        criterion="gini",
        random_state=42
    ))
])

unpruned_tree.fit(X_train, y_train)

unpruned_train_prob = unpruned_tree.predict_proba(X_train)[:, 1]
unpruned_test_prob = unpruned_tree.predict_proba(X_test)[:, 1]

unpruned_train_pr_auc = average_precision_score(
    y_train, unpruned_train_prob
)
unpruned_test_pr_auc = average_precision_score(
    y_test, unpruned_test_prob
)
unpruned_train_roc_auc = roc_auc_score(
    y_train, unpruned_train_prob
)
unpruned_test_roc_auc = roc_auc_score(
    y_test, unpruned_test_prob
)

unpruned_gap = unpruned_train_pr_auc - unpruned_test_pr_auc

print("\nUnpruned Decision Tree")
print("Training PR-AUC:", round(unpruned_train_pr_auc, 4))
print("Test PR-AUC:", round(unpruned_test_pr_auc, 4))
print("Training ROC-AUC:", round(unpruned_train_roc_auc, 4))
print("Test ROC-AUC:", round(unpruned_test_roc_auc, 4))
print("Train-test PR-AUC gap:", round(unpruned_gap, 4))


# Manually calculate root-node Gini impurity
class_counts = y_train.value_counts()
total_count = len(y_train)

p0 = class_counts.get(0, 0) / total_count
p1 = class_counts.get(1, 0) / total_count

manual_root_gini = 1 - (p0 ** 2 + p1 ** 2)

library_root_gini = (
    unpruned_tree.named_steps["classifier"].tree_.impurity[0]
)

print("\nRoot Node Gini Impurity")
print("Manual Gini:", manual_root_gini)
print("Scikit-learn Gini:", library_root_gini)

assert abs(manual_root_gini - library_root_gini) <= 1e-9

print("Manual and library Gini values match!")


# Model 2: Pruned Decision Tree
pruned_tree = Pipeline([
    ("preprocessor", tree_preprocessor),
    ("classifier", DecisionTreeClassifier(
        criterion="gini",
        max_depth=4,
        min_samples_leaf=20,
        random_state=42
    ))
])

pruned_tree.fit(X_train, y_train)

pruned_train_prob = pruned_tree.predict_proba(X_train)[:, 1]
pruned_test_prob = pruned_tree.predict_proba(X_test)[:, 1]

pruned_train_pr_auc = average_precision_score(
    y_train, pruned_train_prob
)
pruned_test_pr_auc = average_precision_score(
    y_test, pruned_test_prob
)
pruned_train_roc_auc = roc_auc_score(
    y_train, pruned_train_prob
)
pruned_test_roc_auc = roc_auc_score(
    y_test, pruned_test_prob
)

pruned_gap = pruned_train_pr_auc - pruned_test_pr_auc

print("\nPruned Decision Tree")
print("Training PR-AUC:", round(pruned_train_pr_auc, 4))
print("Test PR-AUC:", round(pruned_test_pr_auc, 4))
print("Training ROC-AUC:", round(pruned_train_roc_auc, 4))
print("Test ROC-AUC:", round(pruned_test_roc_auc, 4))
print("Train-test PR-AUC gap:", round(pruned_gap, 4))


# Print the pruned tree rules, with maximum depth 4
feature_names = (
    pruned_tree.named_steps["preprocessor"].get_feature_names_out()
)

tree_rules = export_text(
    pruned_tree.named_steps["classifier"],
    feature_names=list(feature_names),
    max_depth=4
)

print("\nPruned Decision Tree Rules")
print(tree_rules)


# Save Task 13 results
with open(
    "reports/partB_cancel_risk.md",
    "a",
    encoding="utf-8"
) as file:

    file.write("\n\n## Task 13: Interpretable Decision Tree and Pruning\n\n")

    file.write("### Unpruned Decision Tree\n\n")
    file.write(f"- Training PR-AUC: {unpruned_train_pr_auc:.4f}\n")
    file.write(f"- Test PR-AUC: {unpruned_test_pr_auc:.4f}\n")
    file.write(f"- Training ROC-AUC: {unpruned_train_roc_auc:.4f}\n")
    file.write(f"- Test ROC-AUC: {unpruned_test_roc_auc:.4f}\n")
    file.write(f"- Train-test PR-AUC gap: {unpruned_gap:.4f}\n\n")

    file.write("### Root Node Gini Impurity\n\n")
    file.write(f"- Manual Gini: {manual_root_gini:.12f}\n")
    file.write(f"- Library Gini: {library_root_gini:.12f}\n")
    file.write("- Manual and library values match within 1e-9.\n\n")

    file.write("### Pruned Decision Tree\n\n")
    file.write("- Criterion: Gini\n")
    file.write("- Maximum depth: 4\n")
    file.write("- Minimum samples per leaf: 20\n")
    file.write(f"- Training PR-AUC: {pruned_train_pr_auc:.4f}\n")
    file.write(f"- Test PR-AUC: {pruned_test_pr_auc:.4f}\n")
    file.write(f"- Training ROC-AUC: {pruned_train_roc_auc:.4f}\n")
    file.write(f"- Test ROC-AUC: {pruned_test_roc_auc:.4f}\n")
    file.write(f"- Train-test PR-AUC gap: {pruned_gap:.4f}\n\n")

    file.write("### Pruned Tree Rules\n\n")
    file.write("```text\n")
    file.write(tree_rules)
    file.write("\n```\n")

print("\nTask 13 results saved successfully!")


# Task 14: Threshold Tuning by Business Cost

print("\nTask 14: Threshold Tuning by Business Cost")

import json
import os

# Select the Task 12 winner: Default Logistic Regression
selected_model = task12_models["Default Logistic Regression"]

# Generate out-of-fold probabilities using training data only
oof_probabilities = cross_val_predict(
    selected_model,
    train,
    y_train,
    cv=task12_cv,
    method="predict_proba",
    n_jobs=1
)[:, 1]

# Business costs
FALSE_NEGATIVE_COST = 120
FALSE_POSITIVE_COST = 15


def calculate_business_cost(actual, probabilities, threshold):
    predictions = (probabilities >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        actual,
        predictions,
        labels=[0, 1]
    ).ravel()

    total_cost = (
        FALSE_NEGATIVE_COST * fn
        + FALSE_POSITIVE_COST * fp
    )

    cost_per_1000 = (total_cost / len(actual)) * 1000

    precision = precision_score(
        actual, predictions, zero_division=0
    )
    recall = recall_score(
        actual, predictions, zero_division=0
    )

    return {
        "threshold": threshold,
        "cost_per_1000": cost_per_1000,
        "precision": precision,
        "recall": recall,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp
    }


# Sweep thresholds from 0.05 to 0.95 in steps of 0.01
thresholds = np.round(
    np.arange(0.05, 0.951, 0.01), 2
)

threshold_results = []

for threshold in thresholds:
    result = calculate_business_cost(
        y_train,
        oof_probabilities,
        threshold
    )
    threshold_results.append(result)

threshold_table = pd.DataFrame(threshold_results)

# Select threshold with minimum training out-of-fold cost
best_index = threshold_table["cost_per_1000"].idxmin()
best_threshold = float(
    threshold_table.loc[best_index, "threshold"]
)

print("\nBest Threshold Selected on Training OOF Predictions")
print("Selected threshold:", best_threshold)
print(
    "Training OOF cost per 1,000 orders:",
    round(threshold_table.loc[best_index, "cost_per_1000"], 2)
)


# Fit the selected model on the full training dataset
selected_model.fit(train, y_train)
import joblib
os.makedirs("models", exist_ok=True)

joblib.dump(
    selected_model,
    "models/cancel_logistic_pipeline.joblib"
)

print("Selected Logistic Regression model saved successfully!")

# Generate probabilities for the untouched test dataset
test_probabilities = selected_model.predict_proba(test)[:, 1]

# Evaluate at the selected threshold and at the default 0.5
best_threshold_test = calculate_business_cost(
    y_test,
    test_probabilities,
    best_threshold
)

default_threshold_test = calculate_business_cost(
    y_test,
    test_probabilities,
    0.50
)


def print_threshold_result(label, result):
    print(f"\n{label}")
    print("Threshold:", result["threshold"])
    print("Confusion matrix:")
    print([
        [result["tn"], result["fp"]],
        [result["fn"], result["tp"]]
    ])
    print("Precision:", round(result["precision"], 4))
    print("Recall:", round(result["recall"], 4))
    print(
        "Cost per 1,000 orders (INR):",
        round(result["cost_per_1000"], 2)
    )


print_threshold_result(
    "Test Results at Selected Threshold",
    best_threshold_test
)

print_threshold_result(
    "Test Results at Default Threshold 0.50",
    default_threshold_test
)


# Save selected threshold
os.makedirs("models", exist_ok=True)

threshold_metadata = {
    "selected_model": "Default Logistic Regression",
    "threshold": best_threshold,
    "selection_method": "Minimum business cost on training out-of-fold predictions",
    "false_negative_cost_inr": FALSE_NEGATIVE_COST,
    "false_positive_cost_inr": FALSE_POSITIVE_COST
}

with open(
    "models/cancel_threshold.json",
    "w",
    encoding="utf-8"
) as file:
    json.dump(threshold_metadata, file, indent=4)


# Save threshold sweep and report
threshold_table.to_csv(
    "reports/task14_threshold_sweep.csv",
    index=False
)

with open(
    "reports/partB_cancel_risk.md",
    "a",
    encoding="utf-8"
) as file:

    file.write("\n\n## Task 14: Threshold Tuning by Business Cost\n\n")
    file.write(
        "The threshold was selected using out-of-fold probabilities "
        "from the training set only. The test set was not used for "
        "threshold selection.\n\n"
    )

    file.write(f"- Selected model: Default Logistic Regression\n")
    file.write(f"- Selected threshold: {best_threshold:.2f}\n")
    file.write(
        f"- False-negative cost: INR {FALSE_NEGATIVE_COST}\n"
    )
    file.write(
        f"- False-positive cost: INR {FALSE_POSITIVE_COST}\n\n"
    )

    file.write("### Test results at selected threshold\n\n")
    file.write(
        pd.DataFrame([best_threshold_test]).round(4).to_markdown(index=False)
    )

    file.write("\n\n### Test results at default threshold 0.50\n\n")
    file.write(
        pd.DataFrame([default_threshold_test]).round(4).to_markdown(index=False)
    )

print("\nThreshold saved to models/cancel_threshold.json")
print("Threshold sweep saved successfully!")
print("\nTask 14 results saved successfully!")




