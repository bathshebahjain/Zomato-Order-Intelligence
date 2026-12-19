
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

TRAIN_PATH = ROOT / "data" / "train_imputed.csv"
TEST_PATH = ROOT / "data" / "test_imputed.csv"
OUTPUT_PATH = ROOT / "reports" / "partE_drift_report.csv"

# Features used for drift monitoring
NUMERIC_FEATURES = [
    "items",
    "order_value_inr",
    "distance_km",
    "prep_time_min",
    "rider_load"
]

CATEGORICAL_FEATURES = [
    "city",
    "weather",
    "payment_mode",
    "promo_used"
]


def calculate_psi(reference, current, bins=10):
    """Calculate Population Stability Index."""

    reference = pd.Series(reference).dropna()
    current = pd.Series(current).dropna()

    if reference.nunique() <= 1:
        return 0.0

    edges = np.unique(
        np.quantile(reference, np.linspace(0, 1, bins + 1))
    )

    if len(edges) < 2:
        return 0.0

    edges[0] = -np.inf
    edges[-1] = np.inf

    ref_counts = np.histogram(reference, bins=edges)[0]
    cur_counts = np.histogram(current, bins=edges)[0]

    ref_share = ref_counts / len(reference)
    cur_share = cur_counts / len(current)

    ref_share = np.clip(ref_share, 0.0001, None)
    cur_share = np.clip(cur_share, 0.0001, None)

    return float(
        np.sum((cur_share - ref_share) *
               np.log(cur_share / ref_share))
    )


def calculate_categorical_psi(reference, current):
    """Calculate PSI for categorical features."""

    ref_share = reference.value_counts(normalize=True)
    cur_share = current.value_counts(normalize=True)

    categories = ref_share.index.union(cur_share.index)

    ref_share = ref_share.reindex(categories, fill_value=0)
    cur_share = cur_share.reindex(categories, fill_value=0)

    ref_share = np.clip(ref_share, 0.0001, None)
    cur_share = np.clip(cur_share, 0.0001, None)

    return float(
        np.sum((cur_share - ref_share) *
               np.log(cur_share / ref_share))
    )


def main():
    train = pd.read_csv(TRAIN_PATH)
    test = pd.read_csv(TEST_PATH)

    results = []

    for feature in NUMERIC_FEATURES:
        psi = calculate_psi(train[feature], test[feature])
        results.append({
            "feature": feature,
            "type": "numeric",
            "psi": psi
        })

    for feature in CATEGORICAL_FEATURES:
        psi = calculate_categorical_psi(
            train[feature].astype(str),
            test[feature].astype(str)
        )
        results.append({
            "feature": feature,
            "type": "categorical",
            "psi": psi
        })

    report = pd.DataFrame(results)

    report["drift_status"] = np.where(
        report["psi"] < 0.10,
        "No significant drift",
        np.where(
            report["psi"] < 0.25,
            "Moderate drift",
            "High drift"
        )
    )

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    report.to_csv(OUTPUT_PATH, index=False)

    print("\nDRIFT DETECTION RESULTS")
    print("=" * 55)
    print(report.to_string(index=False))
    print("\nDrift report saved to:")
    print(OUTPUT_PATH.relative_to(ROOT))


if __name__ == "__main__":
    main()
