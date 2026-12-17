# Part B - Delivery Time Regression

## Task 1: Problem Framing

- Target: `delivery_time_min`
- Problem type: Regression
- Success metric: RMSE in minutes
- Baseline: Training-set mean delivery time
- Success criterion: At least 30% RMSE reduction

## Baseline Result

- Baseline prediction: 53.92 minutes
- Baseline test RMSE: 14.75 minutes

## Task 5: Tree Ensembles

- Random Forest OOB R-squared: 0.7012
- Random Forest validation R-squared: 0.6982
- XGBoost best iteration: 251
- XGBoost validation RMSE: 7.3852

### Top 5 Impurity-Based Importances

| feature                            |   importance |
|:-----------------------------------|-------------:|
| numeric__distance_km               |    0.65607   |
| categorical__weather_heavy_rain    |    0.0529277 |
| numeric__order_value_inr           |    0.0504753 |
| numeric__restaurant_frequency      |    0.037931  |
| numeric__distance_rain_interaction |    0.0364107 |

### Top 5 Permutation Importances

| feature                            |   importance |
|:-----------------------------------|-------------:|
| numeric__distance_km               |    1.08379   |
| categorical__weather_heavy_rain    |    0.138129  |
| numeric__peak_hour                 |    0.0550621 |
| numeric__distance_rain_interaction |    0.0395384 |
| numeric__day_sin                   |    0.0024017 |

Impurity importance measures how much a feature reduces impurity in the trees, whereas permutation importance measures the reduction in validation performance when a feature is shuffled. They may disagree because correlated features can share predictive information and tree impurity can favour certain feature types.


## Task 7: Residual and Segment Analysis

- Final test RMSE: 7.4149 minutes
- Final test MAE: 5.7209 minutes
- Final test R-squared: 0.7473
- Residual mean: 0.0641 minutes
- Residual standard deviation: 7.4162 minutes

### Results by City

| segment   |   orders |   RMSE |   residual_mean |   residual_std |
|:----------|---------:|-------:|----------------:|---------------:|
| Bengaluru |      518 | 7.1503 |         -0.0182 |         7.1572 |
| Delhi     |      450 | 6.9999 |          0.0533 |         7.0075 |
| Hyderabad |      426 | 7.4464 |          0.0965 |         7.4546 |
| Mumbai    |      525 | 7.3928 |          0.2481 |         7.3957 |
| Pune      |      473 | 8.052  |         -0.069  |         8.0603 |

### Results by Distance Band

| segment   |   orders |   RMSE |   residual_mean |   residual_std |
|:----------|---------:|-------:|----------------:|---------------:|
| short     |      950 | 6.5606 |          0.2161 |         6.5605 |
| medium    |     1112 | 7.838  |         -0.2257 |         7.8383 |
| long      |      330 | 8.2222 |          0.6029 |         8.2126 |

Distance bands use short (<=3 km), medium (>3 to 7 km), and long (>7 km). Orders with missing distance are reported separately and excluded from the three distance bands.


## Task 7: Residual and Segment Analysis

- Final test RMSE: 7.4149 minutes
- Final test MAE: 5.7209 minutes
- Final test R-squared: 0.7473
- Residual mean: 0.0641 minutes
- Residual standard deviation: 7.4162 minutes

### Results by City

| segment   |   orders |   RMSE |   residual_mean |   residual_std |
|:----------|---------:|-------:|----------------:|---------------:|
| Bengaluru |      518 | 7.1503 |         -0.0182 |         7.1572 |
| Delhi     |      450 | 6.9999 |          0.0533 |         7.0075 |
| Hyderabad |      426 | 7.4464 |          0.0965 |         7.4546 |
| Mumbai    |      525 | 7.3928 |          0.2481 |         7.3957 |
| Pune      |      473 | 8.052  |         -0.069  |         8.0603 |

### Results by Distance Band

| segment          |   orders |    RMSE |   residual_mean |   residual_std |
|:-----------------|---------:|--------:|----------------:|---------------:|
| short            |      950 |  6.5606 |          0.2161 |         6.5605 |
| medium           |     1112 |  7.838  |         -0.2257 |         7.8383 |
| long             |      330 |  8.2222 |          0.6029 |         8.2126 |
| distance missing |       91 | 15.2322 |          0.3525 |        15.3124 |

Distance bands use short (<=3 km), medium (>3 to 7 km), and long (>7 km). Orders with missing distance are reported separately and excluded from the three distance bands.


## Task 7: Residual and Segment Analysis

- Final test RMSE: 7.4149 minutes
- Final test MAE: 5.7209 minutes
- Final test R-squared: 0.7473
- Residual mean: 0.0641 minutes
- Residual standard deviation: 7.4162 minutes

### Results by City

| segment   |   orders |   RMSE |   residual_mean |   residual_std |
|:----------|---------:|-------:|----------------:|---------------:|
| Bengaluru |      518 | 7.1503 |         -0.0182 |         7.1572 |
| Delhi     |      450 | 6.9999 |          0.0533 |         7.0075 |
| Hyderabad |      426 | 7.4464 |          0.0965 |         7.4546 |
| Mumbai    |      525 | 7.3928 |          0.2481 |         7.3957 |
| Pune      |      473 | 8.052  |         -0.069  |         8.0603 |

### Results by Distance Band

| segment          |   orders |    RMSE |   residual_mean |   residual_std |
|:-----------------|---------:|--------:|----------------:|---------------:|
| short            |      950 |  6.5606 |          0.2161 |         6.5605 |
| medium           |     1112 |  7.838  |         -0.2257 |         7.8383 |
| long             |      330 |  8.2222 |          0.6029 |         8.2126 |
| distance missing |       91 | 15.2322 |          0.3525 |        15.3124 |

Distance bands use short (<=3 km), medium (>3 to 7 km), and long (>7 km). Orders with missing distance are reported separately and excluded from the three distance bands.

### Task 6 – Hyperparameter Tuning and Experiment Tracking

Hyperparameter tuning was performed using Ridge Regression and XGBoost models. Eight Ridge configurations and twenty randomly sampled XGBoost configurations were evaluated. Cross-validation RMSE and validation RMSE were used to compare model performance, while the test dataset was kept separate during tuning.

The best-performing configuration was XGBoost experiment XGB_012, with a cross-validation RMSE of 7.4808 and validation RMSE of 7.3076.

The selected parameters were 150 estimators, maximum depth of 4, learning rate of 0.1, subsample of 1.0, column subsampling of 1.0, minimum child weight of 1 and regularisation value of 5.

All experiment results were saved in `experiments/experiment_log.csv` for tracking and comparison. The selected model was subsequently evaluated on the test dataset.