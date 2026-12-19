
# Part E – Task 5: Data Drift Detection

## 1. Objective

The objective is to monitor changes in data distribution by comparing training and testing datasets using the Population Stability Index (PSI).

## 2. Methodology

PSI was calculated for five numerical features and four categorical features.

The following interpretation thresholds were used:

- PSI below 0.10: No significant drift.
- PSI from 0.10 to below 0.25: Moderate drift.
- PSI of 0.25 or above: High drift.

## 3. Results

| Feature | PSI | Drift Status |
|---|---:|---|
| items | 0.000744 | No significant drift |
| order_value_inr | 0.001676 | No significant drift |
| distance_km | 0.003281 | No significant drift |
| prep_time_min | 0.003793 | No significant drift |
| rider_load | 0.001070 | No significant drift |
| city | 0.002264 | No significant drift |
| weather | 0.000601 | No significant drift |
| payment_mode | 0.001161 | No significant drift |
| promo_used | 0.000308 | No significant drift |

All nine monitored features showed PSI values below 0.10.

## 4. Conclusion

The comparison found no significant distribution drift between the training and testing datasets. The results indicate that the monitored feature distributions are similar across these two datasets.

This is an initial drift check. Production monitoring should compare the training reference data with newly arriving production data over time.

## 5. Files

- `mlops/drift_detection.py`
- `reports/partE_drift_report.csv`
- `reports/partE_drift_detection.md`
