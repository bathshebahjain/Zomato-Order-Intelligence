# Part B - Neural Network Challenger

## Task 20: Epoch Performance

|   epoch |   train_loss |   val_pr_auc |   learning_rate |
|--------:|-------------:|-------------:|----------------:|
|       1 |     1.29839  |     0.159336 |         0.001   |
|       2 |     1.18257  |     0.189565 |         0.001   |
|       3 |     1.13663  |     0.194844 |         0.001   |
|       4 |     1.09686  |     0.203378 |         0.001   |
|       5 |     1.08066  |     0.210289 |         0.001   |
|       6 |     1.06389  |     0.21164  |         0.001   |
|       7 |     1.04626  |     0.218986 |         0.001   |
|       8 |     1.03396  |     0.223925 |         0.001   |
|       9 |     1.01765  |     0.224507 |         0.001   |
|      10 |     1.01011  |     0.224417 |         0.001   |
|      11 |     0.99771  |     0.224479 |         0.001   |
|      12 |     0.978297 |     0.223239 |         0.001   |
|      13 |     0.9719   |     0.226484 |         0.001   |
|      14 |     0.958697 |     0.223396 |         0.001   |
|      15 |     0.952676 |     0.223135 |         0.001   |
|      16 |     0.941549 |     0.226873 |         0.001   |
|      17 |     0.934937 |     0.220646 |         0.001   |
|      18 |     0.918913 |     0.221203 |         0.001   |
|      19 |     0.907831 |     0.224909 |         0.001   |
|      20 |     0.899779 |     0.226715 |         0.001   |
|      21 |     0.882231 |     0.230332 |         0.0005  |
|      22 |     0.878125 |     0.22561  |         0.0005  |
|      23 |     0.869172 |     0.226257 |         0.0005  |
|      24 |     0.864208 |     0.223927 |         0.0005  |
|      25 |     0.854683 |     0.226128 |         0.0005  |
|      26 |     0.847139 |     0.224853 |         0.00025 |
|      27 |     0.843005 |     0.224498 |         0.00025 |
|      28 |     0.840706 |     0.22546  |         0.00025 |
|      29 |     0.843248 |     0.225076 |         0.00025 |

## Task 21: Final Model Comparison

Both models were evaluated on the same untouched test set. The neural-network threshold was selected using validation data. The Logistic Regression threshold was selected using Stage 2 training out-of-fold predictions.

| Model                       |   PR-AUC |   Recall |   Precision |   Cost per 1000 (INR) |   Threshold |   TN |   FP |   FN |   TP |
|:----------------------------|---------:|---------:|------------:|----------------------:|------------:|-----:|-----:|-----:|-----:|
| Neural Network              |   0.1979 |   0.4586 |      0.1796 |               6327.34 |        0.62 | 1906 |  329 |   85 |   72 |
| Stage 2 Logistic Regression |   0.2374 |   0.5287 |      0.1921 |               5900.92 |        0.1  | 1886 |  349 |   74 |   83 |

## Model Recommendation

Stage 2 Logistic Regression is recommended for serving because it achieved at least as strong PR-AUC and lower or equal operating cost. It is also easier to interpret and explain to operations teams. The neural network does not demonstrate enough measured benefit to justify additional deployment complexity.