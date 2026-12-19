
import pandas as pd
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin


def build_features(df, freq_counts):
    df = df.copy()

    # Join restaurant information
    restaurants = pd.read_csv("data/restaurants.csv")
    df = df.merge(
        restaurants[["restaurant_id", "cuisine"]],
        on="restaurant_id",
        how="left"
    )

    # Extract hour and day of week
    order_time = pd.to_datetime(df["order_ts"], errors="coerce")

    df["hour"] = order_time.dt.hour
    df["day_of_week"] = order_time.dt.dayofweek

    # Peak hour: 7 PM to 9 PM inclusive
    df["peak_hour"] = df["hour"].between(19, 21).astype(int)

    # Cyclical time features
    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)

    df["day_sin"] = np.sin(2 * np.pi * df["day_of_week"] / 7)
    df["day_cos"] = np.cos(2 * np.pi * df["day_of_week"] / 7)

    # Frequency encoding of restaurant_id
    df["restaurant_frequency"] = (
        df["restaurant_id"].map(freq_counts).fillna(0)
    )

    # Interaction feature: distance multiplied by rain indicator
    df["is_rain"] = df["weather"].isin(
        ["rain", "heavy rain"]
    ).astype(int)

    df["distance_rain_interaction"] = (
        df["distance_km"] * df["is_rain"]
    )

    # Binned distance feature
    df["distance_band"] = pd.cut(
        df["distance_km"],
        bins=[-np.inf, 3, 7, np.inf],
        labels=["short", "medium", "long"]
    )

    # Keep only features available at ETA estimation time
    features = df[
        [
            "distance_km",
            "order_value_inr",
            "items",
            "hour_sin",
            "hour_cos",
            "day_sin",
            "day_cos",
            "peak_hour",
            "restaurant_frequency",
            "distance_rain_interaction",
            "city",
            "weather",
            "payment_mode",
            "promo_used",
            "cuisine",
            "distance_band"
        ]
    ].copy()

    return features

class FeatureBuilder(BaseEstimator, TransformerMixin):

    def fit(self, X, y=None):
        self.freq_counts_ = X["restaurant_id"].value_counts()
        return self

    def transform(self, X):
        return build_features(X, self.freq_counts_)
