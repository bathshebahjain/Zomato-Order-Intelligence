
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import __main__
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import mean_squared_error, average_precision_score
from src.features import FeatureBuilder, build_features


# --------------------------------------------------
# 1. Project paths and release requirements
# --------------------------------------------------



TRAIN_PATH = ROOT / "data" / "train_imputed.csv"
TEST_PATH = ROOT / "data" / "test_imputed.csv"

ETA_MODEL_PATH = ROOT / "models" / "eta_pipeline.joblib"
CANCEL_MODEL_PATH = ROOT / "models" / "cancel_pipeline.joblib"
ETA_METADATA_PATH = ROOT / "models" / "eta_model_metadata.json"
CANCEL_THRESHOLD_PATH = ROOT / "models" / "cancel_threshold.json"

LOG_PATH = ROOT / "reports" / "partE_release_gates.log"

EXPECTED_FEATURES = 16
MIN_CLASS_SHARE = 0.05
BASELINE_ETA_RMSE = 14.75


# --------------------------------------------------
# 2. Load datasets and saved models
# --------------------------------------------------

def load_project():

    train = pd.read_csv(TRAIN_PATH)
    test = pd.read_csv(TEST_PATH)

    with open(ETA_METADATA_PATH, encoding="utf-8") as f:
        eta_metadata = json.load(f)

    with open(CANCEL_THRESHOLD_PATH, encoding="utf-8") as f:
        cancel_metadata = json.load(f)

    # Make the saved ETA pipeline class available
    __main__.FeatureBuilder = FeatureBuilder

    eta_model = joblib.load(ETA_MODEL_PATH)
    cancel_model = joblib.load(CANCEL_MODEL_PATH)

    return (
        train,
        test,
        eta_metadata,
        cancel_metadata,
        eta_model,
        cancel_model
    )


# --------------------------------------------------
# 3. Data-quality gate
# --------------------------------------------------

def data_quality_gate(train):

    results = []

    restaurant_frequency = train["restaurant_id"].value_counts()

    features = build_features(train, restaurant_frequency)

    target = train["cancelled"]

    missing_count = int(features.isna().sum().sum())

    results.append((
        "Missing values after imputation",
        missing_count == 0,
        f"Found {missing_count}"
    ))

    feature_count = features.shape[1]

    results.append((
        "Expected feature count",
        feature_count == EXPECTED_FEATURES,
        f"Found {feature_count}; expected {EXPECTED_FEATURES}"
    ))

    binary_target = set(target.dropna().unique()).issubset({0, 1})

    results.append((
        "Binary cancellation target",
        binary_target,
        f"Classes: {sorted(target.dropna().unique().tolist())}"
    ))

    constant_columns = [
        col for col in features.columns
        if features[col].nunique(dropna=False) <= 1
    ]

    results.append((
        "No constant features",
        len(constant_columns) == 0,
        f"Constant columns: {constant_columns}"
    ))

    minority_share = float(target.value_counts(normalize=True).min())

    results.append((
        "Minority class share >= 5%",
        minority_share >= MIN_CLASS_SHARE,
        f"Minority share: {minority_share:.4%}"
    ))

    return results


# --------------------------------------------------
# 4. Model-quality gate
# --------------------------------------------------

def model_quality_gate(
    train,
    test,
    eta_model,
    cancel_model,
    eta_metadata
):

    results = []

    # ETA predictions
    eta_predictions = eta_model.predict(test)

    eta_actual = test["delivery_time_min"].to_numpy()

    eta_rmse = float(
        np.sqrt(mean_squared_error(eta_actual, eta_predictions))
    )

    required_eta_rmse = BASELINE_ETA_RMSE * 0.70

    results.append((
        "ETA RMSE improves at least 30%",
        eta_rmse <= required_eta_rmse,
        f"Test RMSE: {eta_rmse:.4f}; required <= {required_eta_rmse:.4f}"
    ))

    # Cancellation probabilities
    cancel_probabilities = cancel_model.predict_proba(test)[:, 1]

    cancellation_rate = float(train["cancelled"].mean())

    cancel_pr_auc = float(
        average_precision_score(
            test["cancelled"],
            cancel_probabilities
        )
    )

    required_pr_auc = 2 * cancellation_rate

    results.append((
        "Cancellation PR-AUC >= 2x positive-class rate",
        cancel_pr_auc >= required_pr_auc,
        f"PR-AUC: {cancel_pr_auc:.4f}; required >= {required_pr_auc:.4f}"
    ))

    results.append((
        "Cancellation probabilities are finite",
        bool(np.isfinite(cancel_probabilities).all()),
        "Checked all test probabilities"
    ))

    return results, eta_predictions, cancel_probabilities


# --------------------------------------------------
# 5. Output-quality gate
# --------------------------------------------------

def output_quality_gate(
    eta_predictions,
    cancel_probabilities,
    threshold
):

    results = []

    eta_positive = bool(
        np.isfinite(eta_predictions).all()
        and (eta_predictions > 0).all()
    )

    results.append((
        "All ETA predictions are positive",
        eta_positive,
        f"Checked {len(eta_predictions)} predictions"
    ))

    cancel_predictions = (
        cancel_probabilities >= threshold
    ).astype(int)

    valid_classes = set(np.unique(cancel_predictions)).issubset({0, 1})

    results.append((
        "Cancellation predictions are binary",
        valid_classes,
        f"Predicted classes: {sorted(np.unique(cancel_predictions).tolist())}"
    ))

    return results


# --------------------------------------------------
# 6. Print and record gate results
# --------------------------------------------------

def print_results(title, results, log):

    print("\n" + "=" * 65)
    print(title)
    print("=" * 65)

    log.append("\n" + title)

    for name, passed, details in results:

        status = "PASS" if passed else "FAIL"

        message = f"[{status}] {name} — {details}"

        print(message)
        log.append(message)

    return all(passed for _, passed, _ in results)


# --------------------------------------------------
# 7. Main release-gate execution
# --------------------------------------------------

def main():

    print("Loading Zomato project data and models...")

    (
        train,
        test,
        eta_metadata,
        cancel_metadata,
        eta_model,
        cancel_model
    ) = load_project()

    log = [
        "PART E - TASK 3: RELEASE GATES",
        "Zomato Order Intelligence Platform"
    ]

    # Run actual checks
    data_results = data_quality_gate(train)

    model_results, eta_predictions, cancel_probabilities = (
        model_quality_gate(
            train,
            test,
            eta_model,
            cancel_model,
            eta_metadata
        )
    )

    output_results = output_quality_gate(
        eta_predictions,
        cancel_probabilities,
        cancel_metadata["threshold"]
    )

    data_pass = print_results(
        "DATA-QUALITY GATE",
        data_results,
        log
    )

    model_pass = print_results(
        "MODEL-QUALITY GATE",
        model_results,
        log
    )

    output_pass = print_results(
        "OUTPUT-QUALITY GATE",
        output_results,
        log
    )

    actual_release_pass = data_pass and model_pass and output_pass

    print("\nACTUAL RELEASE DECISION:",
          "PASS" if actual_release_pass else "FAIL")

    log.append(
        "\nACTUAL RELEASE DECISION: "
        + ("PASS" if actual_release_pass else "FAIL")
    )

    # Deliberately failing demonstration
    print("\n" + "=" * 65)
    print("DELIBERATE FAILURE DEMONSTRATION")
    print("Simulated bad metrics and invalid predictions")
    print("=" * 65)

    failed_demo = [
        ("ETA RMSE improves at least 30%", False,
         "Simulated RMSE: 14.75; required <= 10.325"),
        ("Cancellation PR-AUC >= 2x positive-class rate", False,
         "Simulated PR-AUC: 0.0100; required >= 0.1309"),
        ("All ETA predictions are positive", False,
         "Simulated invalid ETA prediction: -5"),
        ("Cancellation predictions are binary", False,
         "Simulated invalid class: 2")
    ]

    demo_pass = print_results(
        "SIMULATED FAILURE CHECKS",
        failed_demo,
        log
    )

    log.append(
        "\nDELIBERATE FAILURE DEMONSTRATION: "
        + ("PASS" if not demo_pass else "FAIL")
    )

    LOG_PATH.parent.mkdir(exist_ok=True)

    with open(LOG_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(log))

    print("\nVerification log saved to:")
    print(LOG_PATH.relative_to(ROOT))


if __name__ == "__main__":
    main()
