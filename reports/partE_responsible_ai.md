# Part E – Task 6: Responsible AI

## 1. Objective

The objective is to document responsible AI practices and examine whether cancellation-model performance differs across city and payment-method groups.

## 2. Transparency and Explainability

The cancellation model uses Logistic Regression. Its predictions are probabilities, and the selected decision threshold is 0.10. SHAP analysis was also performed in Part B to help explain model predictions.

## 3. Fairness Audit

The test dataset was evaluated separately by city and payment method. Accuracy, precision, recall and false-positive rate were compared. These are group-level diagnostics, not proof that the model is free from bias.

| group_type   | group           |   sample_count |   actual_cancellation_rate |   predicted_cancellation_rate |   accuracy |   precision |   recall |   false_positive_rate |   true_positives |   false_positives |   true_negatives |   false_negatives |
|:-------------|:----------------|---------------:|---------------------------:|------------------------------:|-----------:|------------:|---------:|----------------------:|-----------------:|------------------:|-----------------:|------------------:|
| overall      | all_test_orders |           2392 |                     0.0656 |                        0.8131 |     0.245  |      0.0761 |   0.9427 |                0.804  |              148 |              1797 |              438 |                 9 |
| city         | Bengaluru       |            518 |                     0.0637 |                        0.8359 |     0.2162 |      0.0693 |   0.9091 |                0.8309 |               30 |               403 |               82 |                 3 |
| city         | Delhi           |            450 |                     0.0556 |                        0.7467 |     0.3    |      0.0685 |   0.92   |                0.7365 |               23 |               313 |              112 |                 2 |
| city         | Hyderabad       |            426 |                     0.0681 |                        0.7793 |     0.284  |      0.0843 |   0.9655 |                0.7657 |               28 |               304 |               93 |                 1 |
| city         | Mumbai          |            525 |                     0.0552 |                        0.8552 |     0.1962 |      0.0624 |   0.9655 |                0.8488 |               28 |               421 |               75 |                 1 |
| city         | Pune            |            473 |                     0.0867 |                        0.8351 |     0.2431 |      0.0987 |   0.9512 |                0.8241 |               39 |               356 |               76 |                 2 |
| payment_mode | card            |            466 |                     0.0494 |                        0.7811 |     0.2597 |      0.0577 |   0.913  |                0.7743 |               21 |               343 |              100 |                 2 |
| payment_mode | cod             |            482 |                     0.1307 |                        0.9564 |     0.1701 |      0.1345 |   0.9841 |                0.9523 |               62 |               399 |               20 |                 1 |
| payment_mode | upi             |           1227 |                     0.0505 |                        0.7971 |     0.2453 |      0.0583 |   0.9194 |                0.7906 |               57 |               921 |              244 |                 5 |
| payment_mode | wallet          |            217 |                     0.0415 |                        0.6544 |     0.3779 |      0.0563 |   0.8889 |                0.6442 |                8 |               134 |               74 |                 1 |

## 4. Privacy and Data Protection

- Use only data required for the project purpose.
- Avoid exposing customer identifiers or personal details in logs and reports.
- Restrict access to datasets and saved model files.
- Do not expose private customer information through the API.

## 5. Human Oversight

Cancellation-risk predictions should support, not replace, human decisions. High-risk or disputed cases should be reviewed by customer-support or operations staff.

## 6. Limitations and Responsible Use

- The dataset is synthetic and may not represent real customers.
- Group-level metrics do not establish the cause of performance differences.
- City and payment-method comparisons do not cover every possible source of bias.
- The model should be monitored for data and performance drift.
- Predictions should not be used as the sole reason to deny a customer support or refund request.

## 7. Conclusion

The audit provides transparency about model performance across selected groups and records privacy, human oversight and model limitations. Further testing with representative real-world data and regular monitoring would be required before production use.

## 8. Generated Files

- `mlops/responsible_ai_audit.py`
- `reports/partE_fairness_audit.csv`
- `reports/partE_responsible_ai.md`
