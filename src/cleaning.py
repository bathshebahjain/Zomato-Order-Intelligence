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

