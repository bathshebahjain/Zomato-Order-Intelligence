import pandas as pd
import numpy as np
def load_orders():
    return pd.read_csv(
        "data/orders.csv",
        keep_default_na=False,
        na_values=[""]
    )



def clean_orders(df):
    """
    Clean the orders dataset in the order required by the assignment.
    """
    df = df.copy()

    audit_columns = [
        "distance_km",
        "prep_time_min",
        "rider_load",
        "weather"
    ]

    audit_log = []

    def record_step(step_name):
        missing_count = int(
            df[audit_columns].isna().sum().sum()
        )

        audit_log.append({
            "step": step_name,
            "rows": len(df),
            "missing_values": missing_count
        })

    # Step 1: Remove exact duplicate rows
    df = df.drop_duplicates()
    record_step("Step 1: Remove exact duplicate rows")

    # Step 2: Standardise text fields
    for column in df.select_dtypes(include="object").columns:
        df[column] = df[column].str.strip()

    df["city"] = df["city"].str.title()
    df["city"] = df["city"].replace({"Bangalore": "Bengaluru"})
    
    df["weather"] = df["weather"].replace("NA", np.nan)
    record_step("Step 2: Standardise text fields")

    # Step 3: Correct data types
    iso_dates = pd.to_datetime(
        df["order_ts"], format="%Y-%m-%d %H:%M", errors="coerce"
    )

    dmy_dates = pd.to_datetime(
        df["order_ts"], format="%d/%m/%Y %H:%M", errors="coerce"
    )

    df["order_ts"] = iso_dates.fillna(dmy_dates)

    numeric_columns = [
        "items",
        "order_value_inr",
        "distance_km",
        "prep_time_min",
        "rider_load"
    ]

    df["order_value_inr"] = (
        df["order_value_inr"]
        .astype(str)
        .str.replace(r"(?i)^INR\s*", "", regex=True)
        .str.replace(",", "", regex=False)
    )

    for column in numeric_columns:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    record_step("Step 3: Correct data types")

    # Step 4: Remove impossible values
   
    df = df[df["items"] != 0]
    df = df[df["distance_km"].isna() | (df["distance_km"] > 0)]
   
    record_step("Step 4: Remove impossible values")

    return df, audit_log


def flag_outliers(train, test):
    train = train.copy()
    test = test.copy()

    q1 = train["order_value_inr"].quantile(0.25)
    q3 = train["order_value_inr"].quantile(0.75)

    iqr = q3 - q1

    lower_fence = q1 - 1.5 * iqr
    upper_fence = q3 + 1.5 * iqr

    train["is_value_outlier"] = (
        (train["order_value_inr"] < lower_fence)
        | (train["order_value_inr"] > upper_fence)
    )

    test["is_value_outlier"] = (
        (test["order_value_inr"] < lower_fence)
        | (test["order_value_inr"] > upper_fence)
    )

    print("Training outliers:", train["is_value_outlier"].sum())
    print("Testing outliers:", test["is_value_outlier"].sum())

    return train, test


def impute_train_test(train, test):
    train = train.copy()
    test = test.copy()

    numeric_columns = [
        "distance_km",
        "prep_time_min",
        "rider_load"
    ]

    for column in numeric_columns:
        median_value = train[column].median()

        train[column] = train[column].fillna(median_value)
        test[column] = test[column].fillna(median_value)

    weather_mode = train["weather"].mode()[0]

    train["weather"] = train["weather"].fillna(weather_mode)
    test["weather"] = test["weather"].fillna(weather_mode)

    assert train.isna().sum().sum() == 0, "Training data has missing values!"
    assert test.isna().sum().sum() == 0, "Testing data has missing values!"

    return train, test


def merge_training_data(train):
    train = train.copy()

    restaurants = pd.read_csv("data/restaurants.csv")
    customers = pd.read_csv("data/customers.csv")

    customers = customers.drop(columns=["city"])

    merged = train.merge(
        restaurants,
        on="restaurant_id",
        how="left",
        indicator="_merge_restaurant"
    )

    merged = merged.merge(
        customers,
        on="customer_id",
        how="left",
        indicator="_merge_customer"
    )

    assert (merged["_merge_restaurant"] != "left_only").all()
    assert (merged["_merge_customer"] != "left_only").all()

    print("Restaurant merge completed!")
    print("Customer merge completed!")

    return merged




