
from pathlib import Path
import sys
import json
import joblib
import pandas as pd
import numpy as np

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    confusion_matrix
)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

MODEL_PATH = ROOT / "models" / "cancel_pipeline.joblib"
THRESHOLD_PATH = ROOT / "models" / "cancel_threshold.json"
TEST_PATH = ROOT / "data" / "test_imputed.csv"

CSV_OUTPUT = ROOT / "reports" / "partE_fairness_audit.csv"
MD_OUTPUT = ROOT / "reports" / "partE_responsible_ai.md"


def calculate_group_metrics(actual, probabilities, threshold):
    predictions = (probabilities >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        actual,
        predictions,
        labels=[0, 1]
    ).ravel()

    return {
        "sample_count": len(actual),
        "actual_cancellation_rate": round(float(np.mean(actual)), 4),
        "predicted_cancellation_rate": round(float(np.mean(predictions)), 4),
        "accuracy": round(float(accuracy_score(actual, predictions)), 4),
        "precision": round(float(precision_score(
            actual, predictions, zero_division=0
        )), 4),
        "recall": round(float(recall_score(
            actual, predictions, zero_division=0
        )), 4),
        "false_positive_rate": round(
            float(fp / (fp + tn)) if (fp + tn) else 0.0, 4
        ),
        "true_positives": int(tp),
        "false_positives": int(fp),
        "true_negatives": int(tn),
        "false_negatives": int(fn)
    }


def main():
    print("Loading cancellation model and test data...")

    model = joblib.load(MODEL_PATH)
    test = pd.read_csv(TEST_PATH)

    with open(THRESHOLD_PATH, "r", encoding="utf-8") as file:
        threshold_config = json.load(file)

    threshold = float(threshold_config["threshold"])

    actual = test["cancelled"].astype(int).to_numpy()
    probabilities = model.predict_proba(test)[:, 1]

    if not np.isfinite(probabilities).all():
        raise ValueError("Model produced non-finite probabilities.")

    results = []

    # Overall model performance
    overall = calculate_group_metrics(
        actual, probabilities, threshold
    )
    overall["group_type"] = "overall"
    overall["group"] = "all_test_orders"
    results.append(overall)

    # Compare performance across city and payment groups
    for group_column in ["city", "payment_mode"]:
        for group_name, indices in test.groupby(
            group_column
        ).groups.items():

            indices = np.asarray(list(indices))
            group_actual = actual[indices]
            group_probabilities = probabilities[indices]

            metrics = calculate_group_metrics(
                group_actual,
                group_probabilities,
                threshold
            )

            metrics["group_type"] = group_column
            metrics["group"] = str(group_name)
            results.append(metrics)

    report = pd.DataFrame(results)

    report = report[
        [
            "group_type",
            "group",
            "sample_count",
            "actual_cancellation_rate",
            "predicted_cancellation_rate",
            "accuracy",
            "precision",
            "recall",
            "false_positive_rate",
            "true_positives",
            "false_positives",
            "true_negatives",
            "false_negatives"
        ]
    ]

    CSV_OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    report.to_csv(CSV_OUTPUT, index=False)

    print("\nRESPONSIBLE AI – GROUP FAIRNESS AUDIT")
    print("=" * 75)
    print("Selected model:", threshold_config["selected_model"])
    print("Decision threshold:", threshold)
    print(report.to_string(index=False))

    with open(MD_OUTPUT, "w", encoding="utf-8") as file:
        file.write("# Part E – Task 6: Responsible AI\n\n")

        file.write("## 1. Objective\n\n")
        file.write(
            "The objective is to document responsible AI practices "
            "and examine whether cancellation-model performance "
            "differs across city and payment-method groups.\n\n"
        )

        file.write("## 2. Transparency and Explainability\n\n")
        file.write(
            "The cancellation model uses Logistic Regression. "
            "Its predictions are probabilities, and the selected "
            f"decision threshold is {threshold:.2f}. "
            "SHAP analysis was also performed in Part B to help "
            "explain model predictions.\n\n"
        )

        file.write("## 3. Fairness Audit\n\n")
        file.write(
            "The test dataset was evaluated separately by city "
            "and payment method. Accuracy, precision, recall and "
            "false-positive rate were compared. These are group-level "
            "diagnostics, not proof that the model is free from bias.\n\n"
        )

        file.write(report.to_markdown(index=False))
        file.write("\n\n")

        file.write("## 4. Privacy and Data Protection\n\n")
        file.write(
            "- Use only data required for the project purpose.\n"
            "- Avoid exposing customer identifiers or personal details "
            "in logs and reports.\n"
            "- Restrict access to datasets and saved model files.\n"
            "- Do not expose private customer information through the API.\n\n"
        )

        file.write("## 5. Human Oversight\n\n")
        file.write(
            "Cancellation-risk predictions should support, not replace, "
            "human decisions. High-risk or disputed cases should be "
            "reviewed by customer-support or operations staff.\n\n"
        )

        file.write("## 6. Limitations and Responsible Use\n\n")
        file.write(
            "- The dataset is synthetic and may not represent real customers.\n"
            "- Group-level metrics do not establish the cause of performance "
            "differences.\n"
            "- City and payment-method comparisons do not cover every "
            "possible source of bias.\n"
            "- The model should be monitored for data and performance drift.\n"
            "- Predictions should not be used as the sole reason to deny "
            "a customer support or refund request.\n\n"
        )

        file.write("## 7. Conclusion\n\n")
        file.write(
            "The audit provides transparency about model performance "
            "across selected groups and records privacy, human oversight "
            "and model limitations. Further testing with representative "
            "real-world data and regular monitoring would be required "
            "before production use.\n\n"
        )

        file.write("## 8. Generated Files\n\n")
        file.write(
            "- `mlops/responsible_ai_audit.py`\n"
            "- `reports/partE_fairness_audit.csv`\n"
            "- `reports/partE_responsible_ai.md`\n"
        )

    print("\nResponsible AI report saved to:")
    print(MD_OUTPUT.relative_to(ROOT))

    print("\nFairness audit CSV saved to:")
    print(CSV_OUTPUT.relative_to(ROOT))


if __name__ == "__main__":
    main()
