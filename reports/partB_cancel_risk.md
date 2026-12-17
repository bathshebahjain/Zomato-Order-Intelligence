# Part B – Cancellation Risk Classification

## Task 9: Framing and Imbalance Diagnostics

- Positive class: `cancelled = 1` (cancelled order).
- Negative class: `cancelled = 0` (not cancelled).

### Training Dataset

- Total orders: 9568
- Not cancelled: 8942
- Cancelled: 626
- Cancellation rate: 6.5426%
- No-skill accuracy: 0.9346
- No-skill PR-AUC: 0.0654

### Test Dataset

- Total orders: 2392
- Not cancelled: 2235
- Cancelled: 157
- Cancellation rate: 6.5635%
- No-skill accuracy: 0.9344
- No-skill PR-AUC: 0.0656


## Task 10: Leakage Audit with Evidence

- Deliberately leaky test ROC-AUC: 0.9976

The actual delivery duration is unavailable at order time, because it is observed only after delivery. Refund status is also determined after the order outcome, so both columns must be excluded from a genuine order-time prediction model.

### Leakage Register

| column            | reason                                                 | order_time_decision   |
|:------------------|:-------------------------------------------------------|:----------------------|
| delivery_time_min | Actual delivery duration is known only after delivery. | Exclude               |
| refund_issued     | Refund status is determined after an order outcome.    | Exclude               |
| prep_time_min     | Availability at the time of order is not established.  | Exclude               |
| rider_load        | Availability at the time of order is not established.  | Exclude               |

Accuracy can be misleading because the majority class dominates the dataset, allowing a model to achieve high accuracy while missing cancelled orders. ROC-AUC evaluates ranking across thresholds but can hide poor performance on the rare positive class, so precision-recall AUC is preferred.

## Task 11: Logistic Regression

### Default Logistic Regression

| model                         |   precision |   recall |     f1 |   true_negatives |   false_positives |   false_negatives |   true_positives |
|:------------------------------|------------:|---------:|-------:|-----------------:|------------------:|------------------:|-----------------:|
| Logistic Regression – Default |      0.8333 |   0.0318 | 0.0613 |             2234 |                 1 |               152 |                5 |

### Class-Weighted Logistic Regression

| model                                        |   precision |   recall |     f1 |   true_negatives |   false_positives |   false_negatives |   true_positives |
|:---------------------------------------------|------------:|---------:|-------:|-----------------:|------------------:|------------------:|-----------------:|
| Logistic Regression – Balanced Class Weights |      0.1406 |   0.6752 | 0.2327 |             1587 |               648 |                51 |              106 |

### First Five Test Orders

|   Actual Class |   Predicted Class |   Cancellation Probability |
|---------------:|------------------:|---------------------------:|
|              0 |                 0 |                     0.0455 |
|              0 |                 0 |                     0.0414 |
|              0 |                 0 |                     0.0234 |
|              0 |                 0 |                     0.0196 |
|              1 |                 0 |                     0.1178 |

The class-weighted model assigns greater importance to the minority cancellation class. Precision, recall and F1 were calculated from the confusion matrix and verified against the scikit-learn metrics.


## Task 12: Imbalance-Handling Comparison

Five approaches were compared using stratified five-fold cross-validation. SMOTE was applied inside each training fold only. The test set was not used for model selection.

| model                              |   precision_mean |   recall_mean |   f1_mean |   pr_auc_mean |   pr_auc_std |   roc_auc_mean |
|:-----------------------------------|-----------------:|--------------:|----------:|--------------:|-------------:|---------------:|
| Default Logistic Regression        |           0.3467 |        0.0128 |    0.0246 |        0.2028 |       0.0252 |         0.7362 |
| Class-Weighted Logistic Regression |           0.1329 |        0.6374 |    0.2199 |        0.1935 |       0.0215 |         0.7351 |
| SMOTE Logistic Regression          |           0.131  |        0.6214 |    0.2164 |        0.1923 |       0.0197 |         0.7308 |
| Weighted XGBoost                   |           0.1642 |        0.5    |    0.2471 |        0.1904 |       0.0161 |         0.7311 |
| Class-Weighted Random Forest       |           0.2    |        0.0016 |    0.0031 |        0.1759 |       0.0234 |         0.7135 |

Best approach by mean PR-AUC: **Default Logistic Regression**.


## Task 13: Interpretable Decision Tree and Pruning

### Unpruned Decision Tree

- Training PR-AUC: 1.0000
- Test PR-AUC: 0.0836
- Training ROC-AUC: 1.0000
- Test ROC-AUC: 0.5602
- Train-test PR-AUC gap: 0.9164

### Root Node Gini Impurity

- Manual Gini: 0.122291609574
- Library Gini: 0.122291609574
- Manual and library values match within 1e-9.

### Pruned Decision Tree

- Criterion: Gini
- Maximum depth: 4
- Minimum samples per leaf: 20
- Training PR-AUC: 0.1950
- Test PR-AUC: 0.1921
- Training ROC-AUC: 0.7459
- Test ROC-AUC: 0.7305
- Train-test PR-AUC gap: 0.0030

### Pruned Tree Rules

```text
|--- numeric__distance_km <= 8.27
|   |--- categorical__payment_mode_cod <= 0.50
|   |   |--- numeric__order_value_inr <= 1073.50
|   |   |   |--- numeric__distance_km <= 4.88
|   |   |   |   |--- class: 0
|   |   |   |--- numeric__distance_km >  4.88
|   |   |   |   |--- class: 0
|   |   |--- numeric__order_value_inr >  1073.50
|   |   |   |--- categorical__weather_heavy_rain <= 0.50
|   |   |   |   |--- class: 0
|   |   |   |--- categorical__weather_heavy_rain >  0.50
|   |   |   |   |--- class: 0
|   |--- categorical__payment_mode_cod >  0.50
|   |   |--- numeric__order_value_inr <= 1150.00
|   |   |   |--- numeric__order_value_inr <= 755.50
|   |   |   |   |--- class: 0
|   |   |   |--- numeric__order_value_inr >  755.50
|   |   |   |   |--- class: 0
|   |   |--- numeric__order_value_inr >  1150.00
|   |   |   |--- numeric__distance_km <= 6.10
|   |   |   |   |--- class: 0
|   |   |   |--- numeric__distance_km >  6.10
|   |   |   |   |--- class: 0
|--- numeric__distance_km >  8.27
|   |--- categorical__weather_heavy_rain <= 0.50
|   |   |--- numeric__order_value_inr <= 614.00
|   |   |   |--- numeric__day_sin <= -0.22
|   |   |   |   |--- class: 0
|   |   |   |--- numeric__day_sin >  -0.22
|   |   |   |   |--- class: 0
|   |   |--- numeric__order_value_inr >  614.00
|   |   |   |--- categorical__payment_mode_cod <= 0.50
|   |   |   |   |--- class: 0
|   |   |   |--- categorical__payment_mode_cod >  0.50
|   |   |   |   |--- class: 0
|   |--- categorical__weather_heavy_rain >  0.50
|   |   |--- numeric__hour_sin <= -0.79
|   |   |   |--- class: 1
|   |   |--- numeric__hour_sin >  -0.79
|   |   |   |--- class: 0

```


## Task 14: Threshold Tuning by Business Cost

The threshold was selected using out-of-fold probabilities from the training set only. The test set was not used for threshold selection.

- Selected model: Default Logistic Regression
- Selected threshold: 0.10
- False-negative cost: INR 120
- False-positive cost: INR 15

### Test results at selected threshold

|   threshold |   cost_per_1000 |   precision |   recall |   tn |   fp |   fn |   tp |
|------------:|----------------:|------------:|---------:|-----:|-----:|-----:|-----:|
|         0.1 |         5900.92 |      0.1921 |   0.5287 | 1886 |  349 |   74 |   83 |

### Test results at default threshold 0.50

|   threshold |   cost_per_1000 |   precision |   recall |   tn |   fp |   fn |   tp |
|------------:|----------------:|------------:|---------:|-----:|-----:|-----:|-----:|
|         0.5 |         7631.69 |      0.8333 |   0.0318 | 2234 |    1 |  152 |    5 |

## Task 15: Explanation with SHAP

### Global Feature Importance

The five most important features were identified using mean absolute SHAP values.

| Feature | Mean Absolute SHAP |
|---|---:|
| Order value (INR) | 0.508007 |
| Distance (km) | 0.504949 |
| COD payment | 0.431517 |
| Promotion used | 0.226531 |
| Heavy rain | 0.167043 |

### Individual Order Explanations

The SHAP TreeExplainer was used to explain three test orders: the highest-risk order, an order near the median risk and the lowest-risk order.

**Order 1 – Highest cancellation risk (Test index 373)**

- Base value: 0.185492
- Distance: +1.312211
- Heavy rain: +0.875032
- COD payment: +0.569323
- Raw model output: 2.991185

These features increased the model's cancellation-risk score. The long distance, heavy rain and cash-on-delivery payment contributed positively to the predicted risk.

**Order 2 – Median cancellation risk (Test index 463)**

- Base value: 0.185492
- Distance: -0.645625
- COD payment: -0.328236
- Order value: -0.255120
- Raw model output: -1.094975

These features reduced the model's cancellation-risk score for this order.

**Order 3 – Lowest cancellation risk (Test index 1760)**

- Base value: 0.185492
- Distance: -1.977240
- Promotion used: -0.658165
- Restaurant frequency: -0.560979
- Raw model output: -4.977538

These contributions reduced the model's cancellation-risk score considerably.

### SHAP Additivity Verification

For all three orders, the base value plus the sum of SHAP contributions was compared with the model's raw output (log-odds margin). The absolute differences were below the required tolerance of 0.0001. Therefore, the SHAP additivity checks passed.

### Business Interpretation

The explanations show how individual order characteristics influence the model's cancellation-risk score. Operations teams can use these explanations to understand why an order receives a higher or lower risk score and prioritise appropriate confirmation actions. SHAP contributions describe the model's predictions and do not establish causation.

## Task 16: Model Packaging

The final cancellation-risk model was packaged as a complete pipeline and saved as `models/cancel_pipeline.joblib`.

The selected cancellation threshold was saved separately in `models/cancel_threshold.json` to support consistent prediction decisions.

- Model file: `models/cancel_pipeline.joblib`
- Model size: 483 KB
- Threshold file: `models/cancel_threshold.json`

The packaged model and threshold file were successfully created and are available for reuse.