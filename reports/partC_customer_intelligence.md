# Part C - Customer Intelligence

## Task 1: Customer segmentation

The four behavioural variables were standardised before K-Means. K-Means used 10 initialisations and random_state=42. K was evaluated from 2 through 7 using within-cluster sum of squares and the Dunn index.

|   K |   within_cluster_sum_squares |   dunn_index |
|----:|-----------------------------:|-------------:|
|   2 |                     3587.04  |     0.174048 |
|   3 |                      900.643 |     0.334182 |
|   4 |                      811.791 |     0.010842 |
|   5 |                      741.751 |     0.01377  |
|   6 |                      702.149 |     0.028165 |
|   7 |                      667.213 |     0.028165 |

Selected K: **3**, based on the highest Dunn index; the WCSS elbow was also reviewed.
The WCSS decreases sharply from 3587.04 at K=2 to 900.64 at K=3, followed by much smaller reductions for higher values of K. This indicates an elbow around K=3 and supports the selection of three clusters.

## Task 2: Segment profiles and PCA

|   segment | business_name            |   customer_count |   monthly_orders |   avg_order_value_inr |   promo_share |   late_night_share | recommended_action                                 |
|----------:|:-------------------------|-----------------:|-----------------:|----------------------:|--------------:|-------------------:|:---------------------------------------------------|
|         0 | Late-night customers     |              338 |           5.076  |               647.268 |        0.1501 |             0.4016 | Promote late-night menus and reliable delivery.    |
|         1 | Everyday value customers |              842 |           3.063  |               280.618 |        0.1008 |             0.0545 | Offer value combos and convenient repeat ordering. |
|         2 | High-value regulars      |              620 |           9.0079 |               421.314 |        0.4508 |             0.0974 | Reward loyalty with points and priority offers.    |

### PCA explained variance

| component   |   explained_variance_ratio |   cumulative_variance |
|:------------|---------------------------:|----------------------:|
| PC1         |                   0.534105 |              0.534105 |
| PC2         |                   0.404573 |              0.938679 |
| PC3         |                   0.033699 |              0.972378 |
| PC4         |                   0.027622 |              1        |

Components needed for at least 95% variance: **3**.

### Two-dimensional PCA cluster centroids

|   segment | business_name            |   PC1_centroid |   PC2_centroid |
|----------:|:-------------------------|---------------:|---------------:|
|         0 | Late-night customers     |        1.43396 |       2.23046  |
|         1 | Everyday value customers |       -1.51058 |       0.039807 |
|         2 | High-value regulars      |        1.26972 |      -1.27002  |

PCA is a linear projection and may not preserve nonlinear relationships or all local distances between customers. The two-dimensional view also discards some information when the first two components explain less than all the variance.

## Task 3: Anomaly detection

Anomaly flags were evaluated against anomaly_truth.csv using the combined cleaned training and test orders. Numeric values for the Isolation Forest features were median-imputed.

| method                              |   flagged_count |   true_positives |   precision |   recall |       f1 |
|:------------------------------------|----------------:|-----------------:|------------:|---------:|---------:|
| Z-score |z| > 3 on order_value_inr  |             120 |              120 |    1        |    1     | 1        |
| IQR 1.5x on order_value_inr         |             156 |              120 |    0.769231 |    1     | 0.869565 |
| Isolation Forest contamination 0.01 |             120 |              117 |    0.975    |    0.975 | 0.975    |

## Task 4: Isolation Forest sensitivity and limits

| method                               |   flagged_count |   true_positives |   precision |   recall |       f1 |   contamination |
|:-------------------------------------|----------------:|-----------------:|------------:|---------:|---------:|----------------:|
| Isolation Forest contamination 0.005 |              60 |               60 |       1     |    0.5   | 0.666667 |           0.005 |
| Isolation Forest contamination 0.01  |             120 |              117 |       0.975 |    0.975 | 0.975    |           0.01  |
| Isolation Forest contamination 0.02  |             240 |              120 |       0.5   |    1     | 0.666667 |           0.02  |

The order_value_inr skewness from the combined cleaned data is **10.4566**. A z-score rule can fail when the data are strongly skewed because the mean and standard deviation are pulled by extreme values; multiple extremes can mask one another. The observed skewness should be considered when deciding whether this condition is present in this dataset.

Among the tested Isolation Forest contamination settings, Isolation Forest contamination 0.01 had the highest F1 in this run. The deployment choice should also consider precision, recall, the operational cost of false alarms and the anomaly prevalence.

## Task 5: Item-based collaborative filtering

- Matrix sparsity: **0.917832**
- Global-mean test RMSE: **1.175105**
- Item-based test RMSE: **1.005450**

The item-based method mean-centres each user's training ratings, uses cosine similarity between restaurant columns, considers at most the ten most similar restaurants with positive similarity, and breaks similarity ties by smaller restaurant_id. Held-out ratings are not used to build the recommendation lists.

### Final top-five recommendations

|   user_id |   rank |   restaurant_id |   predicted_rating |
|----------:|-------:|----------------:|-------------------:|
|         1 |      1 |              71 |            2.46908 |
|         1 |      2 |              58 |            2.34394 |
|         1 |      3 |              56 |            2.28861 |
|         1 |      4 |              46 |            2.28239 |
|         1 |      5 |               6 |            2.27868 |
|         2 |      1 |              42 |            4.78152 |
|         2 |      2 |              68 |            4.72365 |
|         2 |      3 |              10 |            4.69883 |
|         2 |      4 |               8 |            4.6801  |
|         2 |      5 |              59 |            4.64461 |
|         3 |      1 |               1 |            4       |
|         3 |      2 |              11 |            4       |
|         3 |      3 |              12 |            4       |
|         3 |      4 |              13 |            4       |
|         3 |      5 |              14 |            4       |