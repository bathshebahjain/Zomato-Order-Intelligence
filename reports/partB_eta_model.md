# Part B – Delivery Time Regression

## Task 1: Problem Framing

- Target: `delivery_time_min`
- Problem type: Regression
- Success metric: RMSE in minutes
- Baseline: Training-set mean delivery time
- Success criterion: At least 30% RMSE reduction

### Baseline Result

- Baseline prediction: 53.92 minutes
- Baseline test RMSE: 14.75 minutes

## Task 2: Feature Engineering and Preprocessing

Feature engineering was performed using numerical, categorical and time-based variables. Cyclical encoding was applied to hour and day features. Peak-hour indicators, restaurant frequency and a distance-rain interaction feature were also created.

- Training features: 9,568 rows and 16 columns
- Testing features: 2,392 rows and 16 columns
- Leakage check: Passed
- Frequency encoding: Training-only frequency counts verified

The preprocessing pipeline transformed the data into 27 columns for both training and testing.

- Processed training shape: (9568, 27)
- Processed testing shape: (2392, 27)
- Matrix rank: 27
- Number of columns: 27
- Full column rank: True

The rank check confirmed that the processed training matrix had full column rank.

## Task 3: Linear Regression and KNN

Linear Regression and K-Nearest Neighbours (KNN) were evaluated using five-fold cross-validation.

- Linear Regression mean CV RMSE: 7.672

### KNN Cross-validation Results

| k | Mean CV RMSE |
|---:|---:|
| 3 | 10.0566 |
| 5 | 9.5331 |
| 7 | 9.3544 |
| 9 | 9.2547 |
| 11 | 9.2160 |
| 13 | 9.1535 |
| 15 | 9.1482 |
| 17 | 9.1404 |
| 19 | 9.1227 |
| 21 | 9.1184 |
| 23 | 9.1140 |
| 25 | 9.1127 |
| 27 | 9.1132 |
| 29 | 9.1197 |
| 31 | 9.1310 |

The best KNN configuration was k = 25, with a mean cross-validation RMSE of 9.1127.

### Three Largest Linear Coefficients

| Feature | Coefficient |
|---|---:|
| Heavy rain | 14.1498 |
| Distance | 11.1562 |
| Rain | 5.5692 |

These coefficients indicate the influence of the corresponding encoded features on the predicted delivery time.

## Task 4: Regularisation

Ridge, Lasso and ElasticNet regression were compared using five-fold cross-validation and alpha tuning.

### Regularisation Comparison

| Model | Best Alpha | CV RMSE | Zero Coefficients |
|---|---:|---:|---:|
| Ridge | 1.930698 | 7.6721 | 0 |
| Lasso | 0.005179 | 7.6701 | 1 |
| ElasticNet | 0.000720 | 7.6719 | 0 |

Lasso achieved the lowest cross-validation RMSE of 7.6701. It also reduced one feature coefficient to zero, namely `categorical__distance_band_medium`. Ridge and ElasticNet retained all coefficients.

## Task 5: Tree Ensembles

- Random Forest OOB R-squared: 0.7012
- Random Forest validation R-squared: 0.6982
- XGBoost best iteration: 251
- XGBoost validation RMSE: 7.3852
- XGBoost validation R-squared: 0.7336

### Top 5 Impurity-Based Importances

| Feature | Importance |
|---|---:|
| numeric__distance_km | 0.656070 |
| categorical__weather_heavy_rain | 0.052928 |
| numeric__order_value_inr | 0.050475 |
| numeric__restaurant_frequency | 0.037931 |
| numeric__distance_rain_interaction | 0.036411 |

### Top 5 Permutation Importances

| Feature | Importance |
|---|---:|
| numeric__distance_km | 1.083787 |
| categorical__weather_heavy_rain | 0.138129 |
| numeric__peak_hour | 0.055062 |
| numeric__distance_rain_interaction | 0.039538 |
| numeric__day_sin | 0.002402 |

Impurity importance measures how much a feature reduces impurity in the trees, whereas permutation importance measures the reduction in validation performance when a feature is shuffled. They may disagree because correlated features can share predictive information and tree impurity can favour certain feature types.

## Task 6: Hyperparameter Tuning and Experiment Tracking

Hyperparameter tuning was performed using Ridge Regression and XGBoost models. Eight Ridge configurations and twenty randomly sampled XGBoost configurations were evaluated. Cross-validation RMSE and validation RMSE were used to compare model performance, while the test dataset was kept separate during tuning.

The best-performing configuration was XGBoost experiment XGB_012, with a cross-validation RMSE of 7.4808 and validation RMSE of 7.3076.

The selected parameters were 150 estimators, maximum depth of 4, learning rate of 0.1, subsample of 1.0, column subsampling of 1.0, minimum child weight of 1 and regularisation value of 5.

All experiment results were saved in `experiments/experiment_log.csv`. The log contains 29 rows, including 28 tuning runs and exactly one final evaluation row.

## Task 7: Residual and Segment Analysis

- Final test RMSE: 7.4149 minutes
- Final test MAE: 5.7209 minutes
- Final test R-squared: 0.7473
- Residual mean: 0.0641 minutes
- Residual standard deviation: 7.4162 minutes

### Results by City

| Segment | Orders | RMSE | Residual Mean | Residual Std |
|---|---:|---:|---:|---:|
| Bengaluru | 518 | 7.1503 | -0.0182 | 7.1572 |
| Delhi | 450 | 6.9999 | 0.0533 | 7.0075 |
| Hyderabad | 426 | 7.4464 | 0.0965 | 7.4546 |
| Mumbai | 525 | 7.3928 | 0.2481 | 7.3957 |
| Pune | 473 | 8.0520 | -0.0690 | 8.0603 |

### Results by Distance Band

| Segment | Orders | RMSE | Residual Mean | Residual Std |
|---|---:|---:|---:|---:|
| Short | 950 | 6.5606 | 0.2161 | 6.5605 |
| Medium | 1,112 | 7.8380 | -0.2257 | 7.8383 |
| Long | 330 | 8.2222 | 0.6029 | 8.2126 |
| Distance missing | 91 | 15.2322 | 0.3525 | 15.3124 |

Distance bands use short (<=3 km), medium (>3 to 7 km), and long (>7 km). Orders with missing distance are reported separately and excluded from the three distance bands.

## Task 8: Model Packaging

The final XGBoost regression pipeline was saved as `models/eta_pipeline.joblib`. Its metadata was saved as `models/eta_model_metadata.json`.

- Model size: 272 KB
- Selected experiment: XGB_012
- Validation RMSE: 7.3076
- Test RMSE: 7.4149
- Test MAE: 5.7209
- Test R-squared: 0.7473
- Features used: 16

The saved model was successfully loaded using Joblib and generated sample predictions. This verified that the packaged model could be reused for future delivery-time predictions.