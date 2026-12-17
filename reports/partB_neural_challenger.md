# Part B – Neural Network Challenger

## Task 17: Neural Network Architecture

A Multi-Layer Perceptron (MLP) was developed using PyTorch for cancellation-risk prediction.

The network used 27 input features and the following architecture:

- Input layer: 27 features
- First hidden layer: 64 neurons with Batch Normalisation and ReLU activation
- Second hidden layer: 32 neurons with Batch Normalisation and ReLU activation
- Output layer: 1 neuron for cancellation prediction

The model parameter count was calculated manually and verified against PyTorch. The verification assertion passed.

## Task 18: Loss Function and Optimiser

Binary Cross-Entropy with Logits Loss (`BCEWithLogitsLoss`) was used as the loss function. Positive-class weighting was applied to address the imbalance between cancelled and non-cancelled orders.

The Adam optimiser was used to update the network weights during training.

## Task 19: DataLoader and Training Functions

PyTorch DataLoader was used to process the training data in batches of 256 observations.

Separate training and evaluation functions were implemented to manage model training and validation. This helped maintain a consistent training process and evaluate model performance across epochs.

## Task 20: Epoch Performance

The neural network was trained for 29 epochs. The following table records training loss, validation PR-AUC and learning rate.

| Epoch | Train Loss | Validation PR-AUC | Learning Rate |
|---:|---:|---:|---:|
| 1 | 1.29839 | 0.159336 | 0.001 |
| 2 | 1.18257 | 0.189565 | 0.001 |
| 3 | 1.13663 | 0.194844 | 0.001 |
| 4 | 1.09686 | 0.203378 | 0.001 |
| 5 | 1.08066 | 0.210289 | 0.001 |
| 6 | 1.06389 | 0.211640 | 0.001 |
| 7 | 1.04626 | 0.218986 | 0.001 |
| 8 | 1.03396 | 0.223925 | 0.001 |
| 9 | 1.01765 | 0.224507 | 0.001 |
| 10 | 1.01011 | 0.224417 | 0.001 |
| 11 | 0.99771 | 0.224479 | 0.001 |
| 12 | 0.978297 | 0.223239 | 0.001 |
| 13 | 0.971900 | 0.226484 | 0.001 |
| 14 | 0.958697 | 0.223396 | 0.001 |
| 15 | 0.952676 | 0.223135 | 0.001 |
| 16 | 0.941549 | 0.226873 | 0.001 |
| 17 | 0.934937 | 0.220646 | 0.001 |
| 18 | 0.918913 | 0.221203 | 0.001 |
| 19 | 0.907831 | 0.224909 | 0.001 |
| 20 | 0.899779 | 0.226715 | 0.001 |
| 21 | 0.882231 | 0.230332 | 0.0005 |
| 22 | 0.878125 | 0.225610 | 0.0005 |
| 23 | 0.869172 | 0.226257 | 0.0005 |
| 24 | 0.864208 | 0.223927 | 0.0005 |
| 25 | 0.854683 | 0.226128 | 0.0005 |
| 26 | 0.847139 | 0.224853 | 0.00025 |
| 27 | 0.843005 | 0.224498 | 0.00025 |
| 28 | 0.840706 | 0.225460 | 0.00025 |
| 29 | 0.843248 | 0.225076 | 0.00025 |

The best validation PR-AUC was approximately 0.2303 at epoch 21. Learning-rate scheduling and early stopping were used during training. The best checkpoint was saved and reloaded successfully.

## Task 21: Final Model Comparison

Both models were evaluated on the same untouched test set. The neural-network threshold was selected using validation data. The Logistic Regression threshold was selected using Stage 2 training out-of-fold predictions.

| Model | PR-AUC | Recall | Precision | Cost per 1000 (INR) | Threshold | TN | FP | FN | TP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Neural Network | 0.1979 | 0.4586 | 0.1796 | 6327.34 | 0.62 | 1906 | 329 | 85 | 72 |
| Stage 2 Logistic Regression | 0.2374 | 0.5287 | 0.1921 | 5900.92 | 0.10 | 1886 | 349 | 74 | 83 |

## Model Recommendation

Stage 2 Logistic Regression is recommended for serving because it achieved stronger PR-AUC, recall and precision, along with a lower operating cost. It is also easier to interpret and explain to operations teams. The neural network does not demonstrate enough measured benefit to justify additional deployment complexity.