import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from src.cleaning import load_orders, clean_orders, flag_outliers, impute_train_test
if __name__ == "__main__":
    print("Part A - Data Foundation and Statistical Audit")

    orders = load_orders()
    print("Raw dataset loaded:", len(orders), "rows")

    cleaned_orders, audit_log = clean_orders(orders)
    print("Cleaned dataset:", len(cleaned_orders), "rows")

    # Task 3: Assertion checks

    assert not cleaned_orders.duplicated().any(), "Duplicate rows found!"

    expected_cities = {
        "Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"
    }
    assert set(cleaned_orders["city"].unique()) == expected_cities, "City values are incorrect!"

    assert (cleaned_orders["items"] >= 1).all(), "Invalid item count found!"

    assert (
        cleaned_orders["distance_km"].isna()
        | (cleaned_orders["distance_km"] > 0)
    ).all(), "Invalid distance found!"

    assert cleaned_orders["order_ts"].notna().all(), "Invalid dates found!"

    assert cleaned_orders["order_ts"].between(
        "2026-01-01 00:00:00",
        "2026-04-30 23:59:00"
    ).all(), "Dates outside the required period!"

    assert pd.api.types.is_numeric_dtype(
        cleaned_orders["order_value_inr"]
    ), "Order value is not numeric!"

    print("All assertion checks passed!")


    # Task 4: Split data into training and testing sets

    train, test = train_test_split(
        cleaned_orders,
        test_size=0.20,
        random_state=42,
        stratify=cleaned_orders["cancelled"]
    )

    train.to_csv("data/train.csv", index=False)
    test.to_csv("data/test.csv", index=False)

    print("Training rows:", len(train))
    print("Testing rows:", len(test))


    # Task 5: Outlier detection and imputation

    train, test = flag_outliers(train, test)

    train, test = impute_train_test(train, test)

    train.to_csv("data/train_imputed.csv", index=False)
    test.to_csv("data/test_imputed.csv", index=False)

    print("Imputed training data saved!")
    print("Imputed testing data saved!")



    with open("reports/partA_data_audit.md", "w", encoding="utf-8") as file:
        file.write("# Part A Data Audit\n\n")
        file.write("| Cleaning Step | Rows Remaining | Missing Values |\n")
        file.write("|---|---:|---:|\n")

        for entry in audit_log:
            file.write(
                f"| {entry['step']} | {entry['rows']} | {entry['missing_values']} |\n"
            )

print("Audit report saved successfully!")