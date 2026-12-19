
# Part E – Task 3: Automated Release Gates

## 1. Objective

The objective of this task is to implement automated release gates to verify data quality, model performance and prediction output quality before releasing the Zomato Order Intelligence Platform.

## 2. Data-Quality Gate

The data-quality checks were performed on the imputed training dataset.

| Check | Result | Status |
|---|---|---|
| Missing values after imputation | 0 | PASS |
| Expected feature count | 16 | PASS |
| Binary cancellation target | Classes 0 and 1 | PASS |
| Constant features | None | PASS |
| Minority class share | 6.5426% | PASS |

All data-quality checks passed.

## 3. Model-Quality Gate

### Delivery-Time Prediction

The baseline ETA RMSE was 14.75 minutes. The final model achieved a test RMSE of 7.4149 minutes.

The improvement was approximately 49.73%, exceeding the required minimum improvement of 30%.

**Result: PASS**

### Cancellation-Risk Prediction

The cancellation positive-class rate was 6.5426%, making the required PR-AUC threshold 0.1309.

The saved cancellation model achieved a test PR-AUC of 0.2225.

**Result: PASS**

Cancellation probabilities were also checked and all values were finite.

## 4. Output-Quality Gate

The output checks confirmed that:

- All 2,392 ETA predictions were positive.
- Cancellation predictions contained only binary values (0 and 1).
- Cancellation probabilities were finite.

All output-quality checks passed.

## 5. Deliberate Failure Demonstration

A simulated failure test was performed to verify that the release gates could identify invalid conditions.

| Simulated condition | Expected result | Actual result |
|---|---|---|
| ETA RMSE of 14.75 | FAIL | FAIL |
| Cancellation PR-AUC of 0.0100 | FAIL | FAIL |
| Negative ETA prediction of -5 | FAIL | FAIL |
| Invalid cancellation class of 2 | FAIL | FAIL |

All four simulated failures were correctly identified, with explanations.

## 6. Final Release Decision

The actual data-quality, model-quality and output-quality gates all passed.

**Final Release Decision: PASS**

The deliberate failure demonstration also confirmed that the automated checks could identify unsuitable model metrics and invalid predictions.

## 7. Verification Log

The complete execution results were saved in:

`reports/partE_release_gates.log`

The automated release-gate implementation is available at:

`mlops/pipeline_gates.py`
