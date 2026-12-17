
# Part B - Stage 3: Neural Network Challenger
# Task 17: Model architecture and parameter count

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from pathlib import Path
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from torch.utils.data import TensorDataset, DataLoader
from sklearn.pipeline import Pipeline
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import StandardScaler

import sys
sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.features import build_features


# 1. Load prepared training and testing data
train = pd.read_csv("data/train_imputed.csv")
test = pd.read_csv("data/test_imputed.csv")

# 2. Learn restaurant frequencies from training data only
freq_counts = train["restaurant_id"].value_counts()

# 3. Build the same leak-free features as Stage 2
X_train = build_features(train, freq_counts)
X_test = build_features(test, freq_counts)

y_train = train["cancelled"].to_numpy()
y_test = test["cancelled"].to_numpy()


# 4. Define numerical and categorical features
numeric_features = [
    "distance_km",
    "order_value_inr",
    "items",
    "hour_sin",
    "hour_cos",
    "day_sin",
    "day_cos",
    "peak_hour",
    "restaurant_frequency",
    "distance_rain_interaction"
]

categorical_features = [
    "city",
    "weather",
    "payment_mode",
    "promo_used",
    "cuisine",
    "distance_band"
]



# 5. Recreate the exact Stage 2 preprocessing

numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(
        drop="first",
        handle_unknown="ignore"
    ))
])

task12_preprocessor = ColumnTransformer([
    ("numeric", numeric_pipeline, numeric_features),
    ("categorical", categorical_pipeline, categorical_features)
])

# Fit preprocessing on training data only
X_train_processed = task12_preprocessor.fit_transform(X_train)
X_test_processed = task12_preprocessor.transform(X_test)

# Convert sparse output into dense NumPy arrays
if hasattr(X_train_processed, "toarray"):
    X_train_processed = X_train_processed.toarray()

if hasattr(X_test_processed, "toarray"):
    X_test_processed = X_test_processed.toarray()

X_train_dense = np.asarray(X_train_processed, dtype=np.float32)
X_test_dense = np.asarray(X_test_processed, dtype=np.float32)

input_features = X_train_dense.shape[1]

print("Training data shape:", X_train_dense.shape)
print("Testing data shape:", X_test_dense.shape)
print("Number of input features:", input_features)



# 6. Define the neural network
class CancellationMLP(nn.Module):

    def __init__(self, input_size):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(input_size, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),

            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),

            nn.Linear(32, 1)
        )

        # He (Kaiming) initialisation
        for layer in self.modules():
            if isinstance(layer, nn.Linear):
                nn.init.kaiming_normal_(
                    layer.weight,
                    nonlinearity="relu"
                )
                nn.init.zeros_(layer.bias)

    def forward(self, x):
        return self.network(x)


# 7. Create the model
model = CancellationMLP(input_features)

print("\nNeural network architecture:")
print(model)


# 8. Calculate parameters using the formula
linear_parameters = (
    (input_features * 64 + 64)
    + (64 * 32 + 32)
    + (32 * 1 + 1)
)

batch_norm_parameters = (64 * 2) + (32 * 2)

formula_count = linear_parameters + batch_norm_parameters

# Calculate parameters directly from PyTorch
pytorch_count = sum(
    p.numel() for p in model.parameters()
)

print("\nParameter count using formula:", formula_count)
print("Parameter count using PyTorch:", pytorch_count)

# Both counts must match
assert formula_count == pytorch_count

print("\nTask 17 parameter-count check passed!")


# TASK 18 and preparation for TASK 19

# Split 20% of training data for validation
X_train_nn, X_val_nn, y_train_nn, y_val_nn = train_test_split(
    X_train_dense,
    y_train,
    test_size=0.20,
    random_state=42,
    stratify=y_train
)

# Calculate positive class weight using training data only
negative_count = (y_train_nn == 0).sum()
positive_count = (y_train_nn == 1).sum()

pos_weight = torch.tensor(
    [negative_count / positive_count],
    dtype=torch.float32
)

# Binary cross-entropy loss with logits and positive class weighting
criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

# Adam optimiser
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

print("\nTask 18: Loss function and optimiser")
print("Positive class weight:", pos_weight.item())
print("Loss function:", criterion)
print("Optimiser:", optimizer)
print("\nTraining and validation split completed!")
print("Training rows:", len(X_train_nn))
print("Validation rows:", len(X_val_nn))


# TASK 19: DataLoader and neural network training loop

# Convert training and validation data into PyTorch tensors
X_train_tensor = torch.tensor(X_train_nn, dtype=torch.float32)
y_train_tensor = torch.tensor(y_train_nn, dtype=torch.float32).reshape(-1, 1)

X_val_tensor = torch.tensor(X_val_nn, dtype=torch.float32)
y_val_tensor = torch.tensor(y_val_nn, dtype=torch.float32).reshape(-1, 1)

# Create datasets
train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
val_dataset = TensorDataset(X_val_tensor, y_val_tensor)

# Create DataLoaders
train_loader = DataLoader(
    train_dataset,
    batch_size=256,
    shuffle=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=256,
    shuffle=False
)


# Function to train for one epoch
def train_one_epoch(model, loader, criterion, optimizer):

    model.train()
    total_loss = 0.0

    for batch_X, batch_y in loader:

        # Step 1: Zero the gradients
        optimizer.zero_grad()

        # Step 2: Forward pass
        outputs = model(batch_X)

        # Step 3: Calculate loss
        loss = criterion(outputs, batch_y)

        # Step 4: Backward pass
        loss.backward()

        # Step 5: Optimiser step
        optimizer.step()

        total_loss += loss.item() * len(batch_X)

    return total_loss / len(loader.dataset)


# Function to evaluate without gradient tracking
def evaluate_loss(model, loader, criterion):

    model.eval()
    total_loss = 0.0

    with torch.no_grad():

        for batch_X, batch_y in loader:

            outputs = model(batch_X)
            loss = criterion(outputs, batch_y)

            total_loss += loss.item() * len(batch_X)

    return total_loss / len(loader.dataset)


# Check DataLoader preparation
print("\nTask 19: DataLoader preparation")
print("Training batches:", len(train_loader))
print("Validation batches:", len(val_loader))
print("Batch size:", train_loader.batch_size)

print("\nTraining loop and evaluation functions are ready!")


# TASK 20: Training, scheduler, early stopping and checkpoint

import copy

# Reduce learning rate when validation PR-AUC stops improving
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode="max",
    factor=0.5,
    patience=3,
    min_lr=0.00001
)

MAX_EPOCHS = 60
EARLY_STOPPING_PATIENCE = 8

best_val_pr_auc = -1.0
epochs_without_improvement = 0
best_weights = None
epoch_records = []

# Train the neural network
for epoch in range(1, MAX_EPOCHS + 1):

    # Training loss
    train_loss = train_one_epoch(
        model, train_loader, criterion, optimizer
    )

    # Validation predictions without gradient tracking
    model.eval()
    val_logits = []
    val_targets = []

    with torch.no_grad():
        for batch_X, batch_y in val_loader:
            outputs = model(batch_X)
            val_logits.extend(outputs.cpu().numpy().ravel())
            val_targets.extend(batch_y.cpu().numpy().ravel())

    val_probabilities = torch.sigmoid(
        torch.tensor(val_logits)
    ).numpy()

    val_pr_auc = average_precision_score(
        val_targets, val_probabilities
    )

    # Record learning rate before scheduler update
    current_lr = optimizer.param_groups[0]["lr"]

    epoch_records.append({
        "epoch": epoch,
        "train_loss": train_loss,
        "val_pr_auc": val_pr_auc,
        "learning_rate": current_lr
    })

    # Update scheduler using validation PR-AUC
    scheduler.step(val_pr_auc)

    # Check for improvement
    if val_pr_auc > best_val_pr_auc:
        best_val_pr_auc = val_pr_auc
        best_weights = copy.deepcopy(model.state_dict())
        epochs_without_improvement = 0
    else:
        epochs_without_improvement += 1

    print(
        f"Epoch {epoch:02d} | "
        f"Train loss: {train_loss:.4f} | "
        f"Val PR-AUC: {val_pr_auc:.4f} | "
        f"LR: {current_lr:.6f}"
    )

    # Early stopping
    if epochs_without_improvement >= EARLY_STOPPING_PATIENCE:
        print(f"\nEarly stopping triggered at epoch {epoch}.")
        break


# Restore the best weights
model.load_state_dict(best_weights)

# Save the best checkpoint
Path("models").mkdir(parents=True, exist_ok=True)

checkpoint_path = Path("models/cancel_mlp.pt")
torch.save(model.state_dict(), checkpoint_path)

# Reload into a freshly constructed model
reloaded_model = CancellationMLP(input_features)

reloaded_model.load_state_dict(
    torch.load(checkpoint_path, map_location="cpu", weights_only=True)
)

reloaded_model.eval()
model.eval()

# Compare validation logits before and after reloading
with torch.no_grad():
    original_logits = model(X_val_tensor)
    reloaded_logits = reloaded_model(X_val_tensor)

max_difference = torch.max(
    torch.abs(original_logits - reloaded_logits)
).item()

print("\nTask 20: Checkpoint verification")
print("Best validation PR-AUC:", round(best_val_pr_auc, 4))
print("Epochs completed:", len(epoch_records))
print("Checkpoint:", checkpoint_path)
print("Maximum logit difference:", max_difference)

assert max_difference < 1e-6, "Checkpoint reload verification failed!"

# Save and display the epoch table
epoch_table = pd.DataFrame(epoch_records)

Path("reports").mkdir(parents=True, exist_ok=True)

epoch_table.to_csv(
    "reports/partB_neural_epoch_log.csv",
    index=False
)

print("\nEpoch performance table:")
print(epoch_table.to_string(index=False))

print("\nTask 20 checkpoint reload assertion passed!")



# ============================================================
# TASK 21: FINAL TEST-SET COMPARISON AND MODEL RECOMMENDATION
# ============================================================

import json
import joblib

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    precision_score,
    recall_score,
    confusion_matrix
)

from src.pipeline_features import FeatureBuilder


# ------------------------------------------------------------
# 1. Calculate neural-network validation probabilities
# ------------------------------------------------------------

model.eval()

with torch.no_grad():
    val_logits = model(X_val_tensor).cpu().numpy().ravel()

val_probabilities = 1 / (1 + np.exp(-val_logits))


# ------------------------------------------------------------
# 2. Select neural-network threshold using validation data
#    Never use the test set for threshold selection
# ------------------------------------------------------------

FALSE_NEGATIVE_COST = 120
FALSE_POSITIVE_COST = 15

thresholds = np.round(
    np.arange(0.05, 0.951, 0.01), 2
)

validation_costs = []

for threshold in thresholds:

    val_predictions = (
        val_probabilities >= threshold
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_val_nn,
        val_predictions,
        labels=[0, 1]
    ).ravel()

    cost = (
        FALSE_NEGATIVE_COST * fn
        + FALSE_POSITIVE_COST * fp
    )

    cost_per_1000 = (
        cost / len(y_val_nn)
    ) * 1000

    validation_costs.append(cost_per_1000)


best_index = int(np.argmin(validation_costs))
mlp_threshold = float(thresholds[best_index])

print("\nTask 21: Neural Network Threshold")
print("Selected validation threshold:", mlp_threshold)
print(
    "Validation cost per 1,000 orders:",
    round(validation_costs[best_index], 2)
)


# ------------------------------------------------------------
# 3. Prepare the best Stage 2 model:
#    Default Logistic Regression
# ------------------------------------------------------------

numeric_features = [
    "distance_km",
    "order_value_inr",
    "items",
    "hour_sin",
    "hour_cos",
    "day_sin",
    "day_cos",
    "peak_hour",
    "restaurant_frequency",
    "distance_rain_interaction"
]

categorical_features = [
    "city",
    "weather",
    "payment_mode",
    "promo_used",
    "cuisine",
    "distance_band"
]

numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(
        drop="first",
        handle_unknown="ignore"
    ))
])

logistic_preprocessor = ColumnTransformer([
    ("numeric", numeric_pipeline, numeric_features),
    ("categorical", categorical_pipeline, categorical_features)
])

stage2_model = Pipeline([
    ("features", FeatureBuilder()),
    ("preprocessor", logistic_preprocessor),
    ("classifier", LogisticRegression(
        max_iter=2000,
        random_state=42
    ))
])

# Fit using training data only
X_train_raw = train.drop(columns=["cancelled"])
X_test_raw = test.drop(columns=["cancelled"])

stage2_model.fit(X_train_raw, y_train)


# ------------------------------------------------------------
# 4. Load the Stage 2 selected threshold
# ------------------------------------------------------------

with open(
    "models/cancel_threshold.json",
    "r",
    encoding="utf-8"
) as file:
    threshold_info = json.load(file)

stage2_threshold = float(threshold_info["threshold"])

print("\nStage 2 Logistic Regression Threshold:")
print(stage2_threshold)


# ------------------------------------------------------------
# 5. Generate predictions on the SAME untouched test set
# ------------------------------------------------------------

with torch.no_grad():
    mlp_test_logits = model(
        torch.tensor(X_test_dense, dtype=torch.float32)
    ).cpu().numpy().ravel()

mlp_test_probabilities = (
    1 / (1 + np.exp(-mlp_test_logits))
)

logistic_test_probabilities = (
    stage2_model.predict_proba(X_test_raw)[:, 1]
)


# ------------------------------------------------------------
# 6. Calculate all four required metrics
# ------------------------------------------------------------

def calculate_metrics(
    actual,
    probabilities,
    threshold
):

    predictions = (
        probabilities >= threshold
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        actual,
        predictions,
        labels=[0, 1]
    ).ravel()

    pr_auc = average_precision_score(
        actual,
        probabilities
    )

    precision = precision_score(
        actual,
        predictions,
        zero_division=0
    )

    recall = recall_score(
        actual,
        predictions,
        zero_division=0
    )

    total_cost = (
        FALSE_NEGATIVE_COST * fn
        + FALSE_POSITIVE_COST * fp
    )

    cost_per_1000 = (
        total_cost / len(actual)
    ) * 1000

    return {
        "PR-AUC": pr_auc,
        "Recall": recall,
        "Precision": precision,
        "Cost per 1000 (INR)": cost_per_1000,
        "Threshold": threshold,
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp
    }


mlp_results = calculate_metrics(
    y_test,
    mlp_test_probabilities,
    mlp_threshold
)

logistic_results = calculate_metrics(
    y_test,
    logistic_test_probabilities,
    stage2_threshold
)


# ------------------------------------------------------------
# 7. Display comparison table
# ------------------------------------------------------------

comparison = pd.DataFrame([
    {
        "Model": "Neural Network",
        **mlp_results
    },
    {
        "Model": "Stage 2 Logistic Regression",
        **logistic_results
    }
])

print("\nTASK 21: FINAL MODEL COMPARISON")
print(comparison.round(4).to_string(index=False))


# ------------------------------------------------------------
# 8. Save the comparison and final report
# ------------------------------------------------------------

Path("reports").mkdir(parents=True, exist_ok=True)

comparison.to_csv(
    "reports/task21_model_comparison.csv",
    index=False
)

epoch_table = pd.DataFrame(epoch_records)

report_path = Path(
    "reports/partB_neural_challenger.md"
)

with open(
    report_path,
    "w",
    encoding="utf-8"
) as file:

    file.write("# Part B - Neural Network Challenger\n\n")

    file.write("## Task 20: Epoch Performance\n\n")
    file.write(epoch_table.round(6).to_markdown(index=False))

    file.write("\n\n## Task 21: Final Model Comparison\n\n")

    file.write(
        "Both models were evaluated on the same untouched test set. "
        "The neural-network threshold was selected using validation "
        "data. The Logistic Regression threshold was selected using "
        "Stage 2 training out-of-fold predictions.\n\n"
    )

    file.write(comparison.round(4).to_markdown(index=False))

    # Recommendation based on the actual measured results
    if (
        mlp_results["PR-AUC"] > logistic_results["PR-AUC"]
        and mlp_results["Cost per 1000 (INR)"]
        < logistic_results["Cost per 1000 (INR)"]
    ):
        recommendation = (
            "The neural network is the stronger candidate because "
            "it achieved higher PR-AUC and lower operating cost. "
            "However, the Stage 2 Logistic Regression remains easier "
            "to interpret and explain. The final serving choice "
            "should consider the operational value of the neural "
            "network's performance improvement."
        )

    elif (
        logistic_results["PR-AUC"] >= mlp_results["PR-AUC"]
        and logistic_results["Cost per 1000 (INR)"]
        <= mlp_results["Cost per 1000 (INR)"]
    ):
        recommendation = (
            "Stage 2 Logistic Regression is recommended for serving "
            "because it achieved at least as strong PR-AUC and lower "
            "or equal operating cost. It is also easier to interpret "
            "and explain to operations teams. The neural network "
            "does not demonstrate enough measured benefit to justify "
            "additional deployment complexity."
        )

    else:
        recommendation = (
            "The results show a trade-off between predictive ranking "
            "and operating cost. Compare the four reported metrics "
            "before deployment. Logistic Regression offers easier "
            "interpretability, while the neural network may offer "
            "different cancellation detection performance. Select "
            "the model that best balances recall, precision and "
            "the INR cost for the business."
        )

    file.write("\n\n## Model Recommendation\n\n")
    file.write(recommendation)

print("\nTask 21 comparison saved successfully!")
print("Report:", report_path)
print("Comparison: reports/task21_model_comparison.csv")
