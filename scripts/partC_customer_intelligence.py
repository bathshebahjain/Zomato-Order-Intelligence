"""
Part C - Customer segmentation, anomaly detection and restaurant recommendation
"""

from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    mean_squared_error,
)
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

warnings.filterwarnings("ignore", category=FutureWarning)

DATA = Path("data")
REPORTS = Path("reports")
REPORTS.mkdir(exist_ok=True)

RANDOM_STATE = 42

BEHAVIOUR = [
    "monthly_orders",
    "avg_order_value_inr",
    "promo_share",
    "late_night_share",
]


# ------------------------------------------------------------
# HELPER FUNCTIONS
# ------------------------------------------------------------

def dunn_index(X, labels):
    """Minimum inter-cluster distance / maximum cluster diameter."""

    labels = np.asarray(labels)
    unique_labels = np.unique(labels)

    if len(unique_labels) < 2:
        return np.nan

    max_diameter = 0.0
    min_separation = np.inf

    for label in unique_labels:
        cluster = X[labels == label]

        if len(cluster) > 1:
            diameter = cdist(cluster, cluster).max()
            max_diameter = max(max_diameter, diameter)

    for i, label_a in enumerate(unique_labels):
        cluster_a = X[labels == label_a]

        for label_b in unique_labels[i + 1:]:
            cluster_b = X[labels == label_b]
            separation = cdist(cluster_a, cluster_b).min()
            min_separation = min(min_separation, separation)

    if max_diameter == 0:
        return np.nan

    return float(min_separation / max_diameter)


def segment_description(row):

    if row["monthly_orders"] >= 6 and row["avg_order_value_inr"] >= 400:
        return (
            "High-value regulars",
            "Reward loyalty with points and priority offers."
        )

    if row["promo_share"] >= 0.35:
        return (
            "Promotion seekers",
            "Use targeted coupons and time-limited bundles."
        )

    if row["late_night_share"] >= 0.20:
        return (
            "Late-night customers",
            "Promote late-night menus and reliable delivery."
        )

    if row["monthly_orders"] < 3:
        return (
            "Occasional customers",
            "Use personalised re-engagement offers."
        )

    return (
        "Everyday value customers",
        "Offer value combos and convenient repeat ordering."
    )


def evaluate_flags(y_true, flags, method):

    flags = np.asarray(flags).astype(int)

    return {
        "method": method,
        "flagged_count": int(flags.sum()),
        "true_positives": int(
            ((flags == 1) & (y_true == 1)).sum()
        ),
        "precision": precision_score(
            y_true, flags, zero_division=0
        ),
        "recall": recall_score(
            y_true, flags, zero_division=0
        ),
        "f1": f1_score(
            y_true, flags, zero_division=0
        ),
    }


print("\nPART C - CUSTOMER INTELLIGENCE")
print("Reading project datasets...")


# ------------------------------------------------------------
# TASK 1: CUSTOMER SEGMENTATION USING K-MEANS
# ------------------------------------------------------------

customers = pd.read_csv(DATA / "customers.csv")

missing_columns = [
    c for c in BEHAVIOUR if c not in customers.columns
]

if missing_columns:
    raise ValueError(
        f"Missing customer columns: {missing_columns}"
    )

customer_features = customers[BEHAVIOUR].copy()

customer_features = customer_features.apply(
    pd.to_numeric, errors="coerce"
)

customer_features = customer_features.fillna(
    customer_features.median()
)

scaler = StandardScaler()
X_scaled = scaler.fit_transform(customer_features)

k_results = []
k_models = {}

for k in range(2, 8):

    km = KMeans(
        n_clusters=k,
        n_init=10,
        random_state=RANDOM_STATE,
    )

    labels = km.fit_predict(X_scaled)

    k_models[k] = (km, labels)

    k_results.append({
        "K": k,
        "within_cluster_sum_squares": km.inertia_,
        "dunn_index": dunn_index(X_scaled, labels),
    })

k_table = pd.DataFrame(k_results)

k_table.to_csv(
    REPORTS / "partC_k_selection.csv",
    index=False
)

chosen_k = int(
    k_table.loc[k_table["dunn_index"].idxmax(), "K"]
)

chosen_model, chosen_labels = k_models[chosen_k]

print("\nTask 1 - K selection table")
print(k_table.round(4).to_string(index=False))

print(
    "Selected K using the highest Dunn index:",
    chosen_k
)


# ------------------------------------------------------------
# TASK 2: CUSTOMER SEGMENT PROFILES
# ------------------------------------------------------------

profile_data = customer_features.copy()
profile_data["segment"] = chosen_labels

profile_rows = []

for segment in sorted(np.unique(chosen_labels)):

    subset = profile_data[
        profile_data["segment"] == segment
    ]

    means = subset[BEHAVIOUR].mean()

    name, action = segment_description(means)

    profile_rows.append({
        "segment": int(segment),
        "business_name": name,
        "customer_count": len(subset),
        "monthly_orders": means["monthly_orders"],
        "avg_order_value_inr": means["avg_order_value_inr"],
        "promo_share": means["promo_share"],
        "late_night_share": means["late_night_share"],
        "recommended_action": action,
    })

profile_table = pd.DataFrame(profile_rows)

profile_table.to_csv(
    REPORTS / "partC_segment_profiles.csv",
    index=False
)


# ------------------------------------------------------------
# TASK 2: PCA DIMENSIONALITY REDUCTION
# ------------------------------------------------------------

pca = PCA()
pca.fit(X_scaled)

explained = pca.explained_variance_ratio_
cumulative = np.cumsum(explained)

components_95 = int(
    np.searchsorted(cumulative, 0.95) + 1
)

pca_table = pd.DataFrame({
    "component": [
        f"PC{i+1}" for i in range(len(explained))
    ],
    "explained_variance_ratio": explained,
    "cumulative_variance": cumulative,
})

pca_table.to_csv(
    REPORTS / "partC_pca_variance.csv",
    index=False
)

pca_2d = PCA(n_components=2)
pca_coordinates = pca_2d.fit_transform(X_scaled)

centroid_rows = []

for segment in sorted(np.unique(chosen_labels)):

    centroid = pca_coordinates[
        chosen_labels == segment
    ].mean(axis=0)

    centroid_rows.append({
        "segment": int(segment),
        "business_name": profile_table.loc[
            profile_table["segment"] == segment,
            "business_name"
        ].iloc[0],
        "PC1_centroid": centroid[0],
        "PC2_centroid": centroid[1],
    })

centroid_table = pd.DataFrame(centroid_rows)

centroid_table.to_csv(
    REPORTS / "partC_pca_centroids.csv",
    index=False
)

print("\nTask 2 - Segment profiles")
print(profile_table.round(3).to_string(index=False))

print("\nPCA explained variance")
print(pca_table.round(4).to_string(index=False))

print(
    "Components needed to retain at least 95% variance:",
    components_95
)

print("\nPCA cluster centroid coordinates")
print(centroid_table.round(4).to_string(index=False))
# ------------------------------------------------------------
# TASK 3: ANOMALY DETECTION
# METHODS: Z-SCORE, IQR AND ISOLATION FOREST
# ------------------------------------------------------------

train_orders = pd.read_csv(DATA / "train.csv")
test_orders = pd.read_csv(DATA / "test.csv")

orders = pd.concat(
    [train_orders, test_orders],
    ignore_index=True
)

truth = pd.read_csv(DATA / "anomaly_truth.csv")

if (
    "order_id" not in orders.columns
    or "order_id" not in truth.columns
):
    raise ValueError(
        "order_id must exist in orders and anomaly_truth"
    )

orders = orders.drop_duplicates(
    subset=["order_id"]
).copy()

orders["order_value_inr"] = pd.to_numeric(
    orders["order_value_inr"],
    errors="coerce"
)

truth_ids = set(truth["order_id"].dropna())

y_anomaly = orders["order_id"].isin(
    truth_ids
).astype(int).to_numpy()


# Z-SCORE METHOD

value = orders["order_value_inr"]

std = value.std(ddof=0)

if std == 0 or pd.isna(std):

    z_flags = np.zeros(
        len(orders),
        dtype=int
    )

else:

    z_scores = (
        value - value.mean()
    ) / std

    z_flags = (
        z_scores.abs() > 3
    ).astype(int).to_numpy()


# IQR METHOD

q1 = value.quantile(0.25)
q3 = value.quantile(0.75)

iqr = q3 - q1

lower_bound = q1 - 1.5 * iqr
upper_bound = q3 + 1.5 * iqr

iqr_flags = (
    (value < lower_bound)
    | (value > upper_bound)
).fillna(False).astype(int).to_numpy()


# ISOLATION FOREST METHOD

anomaly_features = [
    "items",
    "order_value_inr",
    "distance_km",
    "prep_time_min",
    "rider_load",
]

missing_anomaly_features = [
    c for c in anomaly_features
    if c not in orders.columns
]

if missing_anomaly_features:
    raise ValueError(
        f"Missing anomaly features: {missing_anomaly_features}"
    )

anomaly_matrix = orders[
    anomaly_features
].apply(
    pd.to_numeric,
    errors="coerce"
)

imputer = SimpleImputer(
    strategy="median"
)

anomaly_matrix_imputed = imputer.fit_transform(
    anomaly_matrix
)

iso = IsolationForest(
    contamination=0.01,
    random_state=RANDOM_STATE,
)

iso.fit(anomaly_matrix_imputed)

if_flags = (
    iso.predict(anomaly_matrix_imputed) == -1
).astype(int)


# COMPARE THE THREE METHODS

anomaly_table = pd.DataFrame([

    evaluate_flags(
        y_anomaly,
        z_flags,
        "Z-score |z| > 3 on order_value_inr"
    ),

    evaluate_flags(
        y_anomaly,
        iqr_flags,
        "IQR 1.5x on order_value_inr"
    ),

    evaluate_flags(
        y_anomaly,
        if_flags,
        "Isolation Forest contamination 0.01"
    ),

])

anomaly_table.to_csv(
    REPORTS / "partC_anomaly_comparison.csv",
    index=False
)

print("\nTask 3 - Anomaly method comparison")

print(
    anomaly_table.round(4).to_string(index=False)
)


# ------------------------------------------------------------
# TASK 4: ISOLATION FOREST SENSITIVITY ANALYSIS
# ------------------------------------------------------------

sensitivity_rows = []

for contamination in [0.005, 0.01, 0.02]:

    model = IsolationForest(
        contamination=contamination,
        random_state=RANDOM_STATE,
    )

    model.fit(anomaly_matrix_imputed)

    flags = (
        model.predict(anomaly_matrix_imputed) == -1
    ).astype(int)

    sensitivity_rows.append(
        evaluate_flags(
            y_anomaly,
            flags,
            f"Isolation Forest contamination {contamination}"
        )
    )

sensitivity_table = pd.DataFrame(
    sensitivity_rows
)

sensitivity_table["contamination"] = [
    0.005, 0.01, 0.02
]

sensitivity_table.to_csv(
    REPORTS / "partC_anomaly_sensitivity.csv",
    index=False
)

print("\nTask 4 - Isolation Forest sensitivity")

print(
    sensitivity_table.round(4).to_string(index=False)
)


# ------------------------------------------------------------
# TASK 5: ITEM-BASED COLLABORATIVE FILTERING
# ------------------------------------------------------------

interactions = pd.read_csv(
    DATA / "interactions.csv"
)

required_columns = {
    "user_id",
    "restaurant_id",
    "rating"
}

if not required_columns.issubset(
    interactions.columns
):
    raise ValueError(
        "interactions.csv must contain user_id, restaurant_id and rating"
    )


# HOLD OUT 20% OF RATINGS

ratings_train, ratings_test = train_test_split(
    interactions,
    test_size=0.20,
    random_state=RANDOM_STATE,
)


# BUILD USER-RESTAURANT MATRIX FROM TRAINING RATINGS

train_matrix = ratings_train.pivot_table(
    index="user_id",
    columns="restaurant_id",
    values="rating",
    aggfunc="mean",
).fillna(0)


# CALCULATE EACH USER'S TRAINING RATING MEAN

user_means = ratings_train.groupby(
    "user_id"
)["rating"].mean()

global_mean = float(
    ratings_train["rating"].mean()
)


# MEAN-CENTRE USER RATINGS

centred_matrix = train_matrix.copy()

for user_id in centred_matrix.index:

    mean = user_means.loc[user_id]

    observed = (
        centred_matrix.loc[user_id] != 0
    )

    centred_matrix.loc[
        user_id, observed
    ] = (
        centred_matrix.loc[
            user_id, observed
        ] - mean
    )


# ITEM-ITEM COSINE SIMILARITY

similarity = pd.DataFrame(
    cosine_similarity(centred_matrix.T),
    index=centred_matrix.columns,
    columns=centred_matrix.columns,
)


# MATRIX SPARSITY

sparsity = 1 - (
    len(interactions)
    / (
        interactions["user_id"].nunique()
        * interactions["restaurant_id"].nunique()
    )
)


# PREDICT A USER'S RATING FOR A RESTAURANT

def predict_item_based(user_id, restaurant_id):

    if user_id not in user_means.index:
        return global_mean

    user_mean = float(
        user_means.loc[user_id]
    )

    if restaurant_id not in similarity.columns:
        return user_mean

    user_ratings = ratings_train[
        ratings_train["user_id"] == user_id
    ]

    neighbours = []

    for row in user_ratings.itertuples(index=False):

        rated_restaurant = row.restaurant_id

        if rated_restaurant == restaurant_id:
            continue

        sim = float(
            similarity.loc[
                restaurant_id,
                rated_restaurant
            ]
        )

        if sim > 0:

            neighbours.append(
                (
                    rated_restaurant,
                    sim,
                    float(row.rating) - user_mean
                )
            )

    neighbours.sort(
        key=lambda x: (-x[1], x[0])
    )

    neighbours = neighbours[:10]

    if not neighbours:
        return user_mean

    numerator = sum(
        sim * centred
        for _, sim, centred in neighbours
    )

    denominator = sum(
        abs(sim)
        for _, sim, _ in neighbours
    )

    if denominator == 0:
        return user_mean

    prediction = (
        user_mean + numerator / denominator
    )

    return float(
        np.clip(prediction, 1, 5)
    )


# TEST GLOBAL-MEAN AND ITEM-BASED RMSE

actual = ratings_test[
    "rating"
].to_numpy(dtype=float)

global_predictions = np.full(
    len(ratings_test),
    global_mean
)

item_predictions = np.array([

    predict_item_based(
        row.user_id,
        row.restaurant_id
    )

    for row in ratings_test.itertuples(
        index=False
    )

])

global_rmse = float(
    np.sqrt(
        mean_squared_error(
            actual,
            global_predictions
        )
    )
)

item_rmse = float(
    np.sqrt(
        mean_squared_error(
            actual,
            item_predictions
        )
    )
)

print("\nTask 5 - Collaborative filtering")

print(
    "Interaction matrix sparsity:",
    round(sparsity, 4)
)

print(
    "Training ratings:",
    len(ratings_train)
)

print(
    "Held-out ratings:",
    len(ratings_test)
)

print(
    "Global-mean RMSE:",
    round(global_rmse, 6)
)

print(
    "Item-based RMSE:",
    round(item_rmse, 6)
)
# ------------------------------------------------------------
# TASK 5: FINAL TOP-5 RESTAURANT RECOMMENDATIONS
# ------------------------------------------------------------

# Refit user means and similarities using all ratings
# for the final recommendation lists.

full_matrix = interactions.pivot_table(
    index="user_id",
    columns="restaurant_id",
    values="rating",
    aggfunc="mean",
).fillna(0)

full_user_means = interactions.groupby(
    "user_id"
)["rating"].mean()

full_global_mean = float(
    interactions["rating"].mean()
)

full_centred = full_matrix.copy()

for user_id in full_centred.index:

    mean = full_user_means.loc[user_id]

    observed = (
        full_centred.loc[user_id] != 0
    )

    full_centred.loc[
        user_id, observed
    ] = (
        full_centred.loc[
            user_id, observed
        ] - mean
    )


full_similarity = pd.DataFrame(
    cosine_similarity(full_centred.T),
    index=full_centred.columns,
    columns=full_centred.columns,
)


# RECOMMEND RESTAURANTS NOT ALREADY RATED BY THE USER

def recommend_for_user(user_id, top_n=5):

    if user_id not in full_user_means.index:
        return []

    user_mean = float(
        full_user_means.loc[user_id]
    )

    rated = set(
        interactions.loc[
            interactions["user_id"] == user_id,
            "restaurant_id"
        ]
    )

    candidates = [
        rid
        for rid in full_similarity.columns
        if rid not in rated
    ]

    predictions = []

    for target in candidates:

        neighbours = []

        user_train_ratings = interactions[
            interactions["user_id"] == user_id
        ]

        for row in user_train_ratings.itertuples(
            index=False
        ):

            sim = float(
                full_similarity.loc[
                    target,
                    row.restaurant_id
                ]
            )

            if sim > 0:

                neighbours.append(
                    (
                        row.restaurant_id,
                        sim,
                        float(row.rating) - user_mean
                    )
                )

        neighbours.sort(
            key=lambda x: (-x[1], x[0])
        )

        neighbours = neighbours[:10]

        if neighbours:

            numerator = sum(
                sim * centred
                for _, sim, centred in neighbours
            )

            denominator = sum(
                abs(sim)
                for _, sim, _ in neighbours
            )

            if denominator == 0:
                prediction = user_mean
            else:
                prediction = (
                    user_mean + numerator / denominator
                )

        else:
            prediction = user_mean

        prediction = float(
            np.clip(prediction, 1, 5)
        )

        predictions.append(
            (int(target), prediction)
        )

    # Highest predicted rating first.
    # Ties are broken by smaller restaurant_id.

    predictions.sort(
       key=lambda x: (-round(x[1], 6), x[0])
    )

    return predictions[:top_n]


# GENERATE RECOMMENDATIONS FOR USERS 1, 2 AND 3

recommendation_rows = []

for user_id in [1, 2, 3]:

    recs = recommend_for_user(
        user_id,
        top_n=5
    )

    for rank, (
        restaurant_id,
        predicted_rating
    ) in enumerate(recs, start=1):

        recommendation_rows.append({
            "user_id": user_id,
            "rank": rank,
            "restaurant_id": restaurant_id,
            "predicted_rating": round(
                predicted_rating, 6
            ),
        })


recommendations = pd.DataFrame(
    recommendation_rows
)

recommendations.to_csv(
    REPORTS / "partC_top5_recommendations.csv",
    index=False
)

print("\nTop 5 restaurant recommendations")

print(
    recommendations.to_string(index=False)
)


# ------------------------------------------------------------
# CREATE THE MAIN PART C REPORT
# ------------------------------------------------------------

skewness = float(
    orders["order_value_inr"].skew()
)

best_iso = sensitivity_table.loc[
    sensitivity_table["f1"].idxmax()
]

report_path = (
    REPORTS / "partC_customer_intelligence.md"
)

with open(
    report_path,
    "w",
    encoding="utf-8"
) as report:

    report.write(
        "# Part C - Customer Intelligence\n\n"
    )

    # TASK 1

    report.write(
        "## Task 1: Customer segmentation\n\n"
    )

    report.write(
        "The four behavioural variables were standardised "
        "before K-Means. K-Means used 10 initialisations "
        "and random_state=42. K was evaluated from 2 "
        "through 7 using within-cluster sum of squares "
        "and the Dunn index.\n\n"
    )

    report.write(
        k_table.round(6).to_markdown(index=False)
    )

    report.write(
        f"\n\nSelected K: **{chosen_k}**, based on the "
        "highest Dunn index; the WCSS elbow was also "
        "reviewed.\n\n"
    )

    # TASK 2

    report.write(
        "## Task 2: Segment profiles and PCA\n\n"
    )

    report.write(
        profile_table.round(4).to_markdown(index=False)
    )

    report.write(
        "\n\n### PCA explained variance\n\n"
    )

    report.write(
        pca_table.round(6).to_markdown(index=False)
    )

    report.write(
        f"\n\nComponents needed for at least 95% "
        f"variance: **{components_95}**.\n\n"
    )

    report.write(
        "### Two-dimensional PCA cluster centroids\n\n"
    )

    report.write(
        centroid_table.round(6).to_markdown(index=False)
    )

    report.write(
        "\n\nPCA is a linear projection and may not "
        "preserve nonlinear relationships or all local "
        "distances between customers. The two-dimensional "
        "view also discards some information when the first "
        "two components explain less than all the variance.\n\n"
    )

    # TASK 3

    report.write(
        "## Task 3: Anomaly detection\n\n"
    )

    report.write(
        "Anomaly flags were evaluated against "
        "anomaly_truth.csv using the combined cleaned "
        "training and test orders. Numeric values for the "
        "Isolation Forest features were median-imputed.\n\n"
    )

    report.write(
        anomaly_table.round(6).to_markdown(index=False)
    )

    # TASK 4

    report.write(
        "\n\n## Task 4: Isolation Forest sensitivity "
        "and limits\n\n"
    )

    report.write(
        sensitivity_table.round(6).to_markdown(index=False)
    )

    report.write(
        f"\n\nThe order_value_inr skewness from the "
        f"combined cleaned data is **{skewness:.4f}**. "
        "A z-score rule can fail when the data are strongly "
        "skewed because the mean and standard deviation "
        "are pulled by extreme values; multiple extremes "
        "can mask one another. The observed skewness should "
        "be considered when deciding whether this condition "
        "is present in this dataset.\n\n"
    )

    report.write(
        f"Among the tested Isolation Forest contamination "
        f"settings, {best_iso['method']} had the highest "
        "F1 in this run. The deployment choice should also "
        "consider precision, recall, the operational cost "
        "of false alarms and the anomaly prevalence.\n\n"
    )

    # TASK 5

    report.write(
        "## Task 5: Item-based collaborative filtering\n\n"
    )

    report.write(
        f"- Matrix sparsity: **{sparsity:.6f}**\n"
    )

    report.write(
        f"- Global-mean test RMSE: **{global_rmse:.6f}**\n"
    )

    report.write(
        f"- Item-based test RMSE: **{item_rmse:.6f}**\n\n"
    )

    report.write(
        "The item-based method mean-centres each user's "
        "training ratings, uses cosine similarity between "
        "restaurant columns, considers at most the ten "
        "most similar restaurants with positive similarity, "
        "and breaks similarity ties by smaller restaurant_id. "
        "Held-out ratings are not used to build the "
        "recommendation lists.\n\n"
    )

    report.write(
        "### Final top-five recommendations\n\n"
    )

    report.write(
        recommendations.to_markdown(index=False)
    )


# ------------------------------------------------------------
# FINAL SUCCESS MESSAGE
# ------------------------------------------------------------

print("\nPART C COMPLETED")

print(
    "Main report: reports/partC_customer_intelligence.md"
)

print(
    "K selection: reports/partC_k_selection.csv"
)

print(
    "Segment profiles: reports/partC_segment_profiles.csv"
)

print(
    "PCA variance: reports/partC_pca_variance.csv"
)

print(
    "PCA centroids: reports/partC_pca_centroids.csv"
)

print(
    "Anomaly comparison: reports/partC_anomaly_comparison.csv"
)

print(
    "Anomaly sensitivity: reports/partC_anomaly_sensitivity.csv"
)

print(
    "Restaurant recommendations: reports/partC_top5_recommendations.csv"
)
