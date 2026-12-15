import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from scipy.stats import shapiro, ttest_ind, mannwhitneyu, f_oneway, kruskal, chi2_contingency
from src.cleaning import load_orders, clean_orders, flag_outliers, impute_train_test, merge_training_data
if __name__ == "__main__":
    print("Part A - Data Foundation and Statistical Audit")

    orders = load_orders()
    print("Raw dataset loaded:", len(orders), "rows")
    print("Raw missing values:", orders.isnull().sum().sum())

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
    train.to_csv("data/train.csv", index=False)
    test.to_csv("data/test.csv", index=False)
    train, test = impute_train_test(train, test)

    train.to_csv("data/train_imputed.csv", index=False)
    test.to_csv("data/test_imputed.csv", index=False)

    print("Imputed training data saved!")
    print("Imputed testing data saved!")

        # Task 5: Merge restaurant and customer data

    merged_train = merge_training_data(train)

    merged_train.to_csv("data/train_merged.csv", index=False)

    print("Merged training data saved!")
    
    # Summary Table 1: Delivery time and cancellation rate by city and weather

    summary_city_weather = merged_train.groupby(
    ["city", "weather"]
    ).agg(
    mean_delivery_time=("delivery_time_min", "mean"),
    order_count=("order_id", "count"),
    cancellation_rate=("cancelled", "mean")
    ).reset_index()

    summary_city_weather["cancellation_rate"] = (
    summary_city_weather["cancellation_rate"] * 100
    ).round(2)

    summary_city_weather["mean_delivery_time"] = (
    summary_city_weather["mean_delivery_time"].round(2)
    )

    print("\nDelivery Time and Cancellation Rate by City and Weather:")
    print(summary_city_weather)

    # Summary Table 2: Percentage of orders with delivery time above 60 minutes by city

    summary_slow_orders = merged_train.groupby("city").agg(
        slow_orders=("delivery_time_min", lambda x: (x > 60).sum()),
        total_orders=("order_id", "count")
    ).reset_index()

    summary_slow_orders["percentage_above_60_min"] = (
        summary_slow_orders["slow_orders"]
        / summary_slow_orders["total_orders"] * 100
    ).round(2)

    print("\nPercentage of Orders with Delivery Time Above 60 Minutes by City:")
    print(summary_slow_orders)

# Task 6: NumPy exercise

# Convert columns into NumPy arrays
delivery_array = merged_train["delivery_time_min"].to_numpy()
city_array = merged_train["city"].to_numpy()
weather_array = merged_train["weather"].to_numpy()

# Get sorted city and weather categories
cities = np.sort(merged_train["city"].unique())
weather_conditions = np.sort(merged_train["weather"].unique())

# Calculate percentage of orders above 60 minutes by city
city_mask = city_array[:, None] == cities[None, :]

slow_percentage_numpy = (
    ((delivery_array[:, None] > 60) & city_mask).sum(axis=0)
    / city_mask.sum(axis=0) * 100
)

# Calculate 5 x 3 mean delivery time matrix
weather_mask = (
    weather_array[:, None] == weather_conditions[None, :]
)

group_mask = city_mask[:, :, None] & weather_mask[:, None, :]

mean_matrix_numpy = (
    (delivery_array[:, None, None] * group_mask).sum(axis=0)
    / group_mask.sum(axis=0)
)

# Compare NumPy percentage with Pandas results
pandas_percentage = (
    merged_train.groupby("city")["delivery_time_min"]
    .apply(lambda x: (x > 60).mean() * 100)
    .reindex(cities).to_numpy()
)

# Compare NumPy matrix with Pandas results
pandas_matrix = (
    merged_train.pivot_table(
        index="city",
        columns="weather",
        values="delivery_time_min",
        aggfunc="mean"
    )
    .reindex(index=cities, columns=weather_conditions)
    .to_numpy()
)

# Assertions
assert np.allclose(
    slow_percentage_numpy, pandas_percentage, atol=1e-6
)

assert np.allclose(
    mean_matrix_numpy, pandas_matrix, atol=1e-6
)

max_difference_percentage = np.max(
    np.abs(slow_percentage_numpy - pandas_percentage)
)

max_difference_mean = np.max(
    np.abs(mean_matrix_numpy - pandas_matrix)
)

print("Maximum difference in slow-order percentage:", max_difference_percentage)
print("Maximum difference in mean delivery time:", max_difference_mean)
print("\nNumPy percentage above 60 minutes by city:")
print(np.round(slow_percentage_numpy, 2))

print("\nNumPy 5 x 3 mean delivery time matrix:")
print(np.round(mean_matrix_numpy, 2))

print("\nBoth NumPy and Pandas results agree within 1e-6!")


# Task 8.4: 95% Confidence Interval for Mean Delivery Time

sample_mean = train["delivery_time_min"].mean()
sample_std = train["delivery_time_min"].std()
sample_size = len(train)

margin_error = 1.96 * (sample_std / np.sqrt(sample_size))

ci_lower = sample_mean - margin_error
ci_upper = sample_mean + margin_error

print("\nHypothesis Test 4: 95% Confidence Interval")
print("Mean delivery time:", round(sample_mean, 2))
print("Lower confidence limit:", round(ci_lower, 2))
print("Upper confidence limit:", round(ci_upper, 2))
# Task 7: EDA calculations

# Skewness before and after log transformation
delivery_skew = merged_train["delivery_time_min"].skew()
delivery_log_skew = np.log1p(merged_train["delivery_time_min"]).skew()

value_skew = merged_train["order_value_inr"].skew()
value_log_skew = np.log1p(merged_train["order_value_inr"]).skew()

# Three features most correlated with delivery time
correlations = (
    train.corr(numeric_only=True)["delivery_time_min"]
    .drop("delivery_time_min")
    .sort_values(key=abs, ascending=False)
    .head(3)
)

# Task 8.1: Clear Weather vs Rain

clear_sample = train[train["weather"] == "clear"]["delivery_time_min"].sample(
    n=500, random_state=42
)

rain_sample = train[train["weather"] == "rain"]["delivery_time_min"].sample(
    n=500, random_state=42
)

clear_normality = shapiro(clear_sample)
rain_normality = shapiro(rain_sample)

if clear_normality.pvalue > 0.05 and rain_normality.pvalue > 0.05:
    test_name = "Independent two-sample t-test"
    test_statistic, test_pvalue = ttest_ind(
        clear_sample, rain_sample, equal_var=False
    )
else:
    test_name = "Mann-Whitney U test"
    test_statistic, test_pvalue = mannwhitneyu(
        clear_sample, rain_sample, alternative="two-sided"
    )

print("\nHypothesis Test 1: Clear Weather vs Rain")
print("Clear Shapiro p-value:", clear_normality.pvalue)
print("Rain Shapiro p-value:", rain_normality.pvalue)
print("Selected test:", test_name)
print("Test statistic:", test_statistic)
print("Test p-value:", test_pvalue)

# Task 8.2: Compare delivery times across five cities

city_groups = [
    train[train["city"] == city]["delivery_time_min"]
    for city in sorted(train["city"].unique())
]

city_normality = {
    city: shapiro(
        train[train["city"] == city]["delivery_time_min"].sample(
            n=500, random_state=42
        )
    )
    for city in sorted(train["city"].unique())
}

city_test_statistic, city_test_pvalue = kruskal(*city_groups)

city_medians = train.groupby("city")["delivery_time_min"].median()

print("\nHypothesis Test 2: Delivery Time Across Five Cities")
for city, result in city_normality.items():
    print(city, "Shapiro p-value:", result.pvalue)

print("Selected test: Kruskal-Wallis")
print("Test statistic:", city_test_statistic)
print("Test p-value:", city_test_pvalue)
print("City medians:")
print(city_medians)

# Hypothesis Test 3: Payment Mode and Cancellation

observed = pd.crosstab(train["payment_mode"], train["cancelled"])

chi2_stat, chi2_pvalue, chi2_dof, expected = chi2_contingency(observed)

expected_table = pd.DataFrame(
    expected,
    index=observed.index,
    columns=observed.columns
)

print("\nHypothesis Test 3: Payment Mode and Cancellation")
print("\nObserved Frequency Table:")
print(observed)

print("\nExpected Frequency Table:")
print(expected_table.round(2))

print("Chi-square statistic:", round(chi2_stat, 4))
print("Degrees of freedom:", chi2_dof)
print("P-value:", chi2_pvalue)

if chi2_pvalue < 0.05:
    print("Decision: Reject H0. Payment mode and cancellation are associated.")
else:
    print("Decision: Fail to reject H0. Insufficient evidence of an association.")
   
with open("reports/partA_data_audit.md", "w", encoding="utf-8") as file:
    file.write("# Part A Data Audit\n\n")

    file.write("## 1. Data Cleaning Audit\n\n")
    file.write("| Cleaning Step | Rows Remaining | Missing Values |\n")
    file.write("|---|---:|---:|\n")

    file.write(f"| Raw dataset | {len(orders)} | {orders.isnull().sum().sum()} |\n")

    for entry in audit_log:
        file.write(
            f"| {entry['step']} | {entry['rows']} | {entry['missing_values']} |\n"
        )

    file.write("\nNote: Missing values increased after standardisation because 240 'NA' entries in the weather column were converted into proper missing values (NaN).\n\n")
    file.write("\n## 2. Delivery Time and Cancellation Rate by City and Weather\n\n")
    file.write(summary_city_weather.to_markdown(index=False))
    file.write("\n\n")

    file.write("## 3. Percentage of Orders with Delivery Time Above 60 Minutes by City\n\n")
    file.write(summary_slow_orders.to_markdown(index=False))
    file.write("\n")

    file.write("\n## 4. Exploratory Data Analysis\n\n")

    file.write("### 4.1 Skewness Before and After Log Transformation\n\n")
    file.write("| Variable | Before Log Transformation | After Log Transformation |\n")
    file.write("|---|---:|---:|\n")
    file.write(f"| Delivery Time | {delivery_skew:.3f} | {delivery_log_skew:.3f} |\n")
    file.write(f"| Order Value | {value_skew:.3f} | {value_log_skew:.3f} |\n\n")

    file.write("### 4.2 Three Features Most Correlated with Delivery Time\n\n")
    file.write("| Feature | Correlation Coefficient |\n")
    file.write("|---|---:|\n")
    for feature, coefficient in correlations.items():
        file.write(f"| {feature} | {coefficient:.3f} |\n")
    file.write("\n")

    file.write("### 4.3 Data Quality Assessment\n\n")
    file.write("| Quality Dimension | Identified Issues | Findings | Cleaning Action |\n")
    file.write("|---|---|---|---|\n")
    file.write("| Accuracy | Zero item counts and non-positive distances | 25 zero-item records and 15 non-positive-distance records | Identified during data-quality checks and addressed during cleaning |\n")
    file.write("| Completeness | Missing values in four columns | 1,491 missing-value occurrences after treating 'NA' as missing | Missing values handled through training-set imputation |\n")
    file.write("| Consistency | Inconsistent city names and date formats | 1,481 city values require standardisation; two date formats identified | Standardised city names and converted dates |\n")
    file.write("| Timeliness | Invalid or out-of-period timestamps | 0; all 12,400 timestamps are valid and within the required period | Validated timestamps against the required date range |\n\n")
    file.write("\n## 5. Hypothesis Testing\n\n")

    file.write("### 5.1 Clear Weather vs Rain\n\n")
    file.write("**H0:** Delivery-time distributions are the same for clear and rainy weather.\n\n")
    file.write("**H1:** Delivery-time distributions differ between clear and rainy weather.\n\n")
    file.write("**Significance level:** 0.05\n\n")
    file.write("Shapiro-Wilk normality test results:\n\n")
    file.write(f"- Clear weather p-value: {clear_normality.pvalue:.3e}\n")
    file.write(f"- Rain weather p-value: {rain_normality.pvalue:.3e}\n\n")

    file.write("Both p-values are below 0.05, indicating non-normal distributions. Therefore, the Mann-Whitney U test was selected.\n\n")

    file.write(f"- U statistic: {test_statistic}\n")
    file.write(f"- P-value: {test_pvalue:.3e}\n")
    file.write(f"- Clear weather median: {clear_sample.median():.2f} minutes\n")
    file.write(f"- Rain median: {rain_sample.median():.2f} minutes\n\n")

    file.write("The p-value is below 0.05, so the null hypothesis is rejected. Delivery times differ significantly between clear and rainy weather. The rain sample has a higher median delivery time.\n\n")

    file.write("**Business interpretation:** Rainy weather may create delivery challenges and increase customer waiting times.\n\n")

    file.write("**Type I Error:** Rejecting a true null hypothesis, concluding that delivery times differ when they actually do not.\n\n")
    file.write("**Type II Error:** Failing to reject a false null hypothesis, missing a real difference in delivery times.\n\n")

    file.write("### 5.2 Delivery Time Across Five Cities\n\n")
    file.write("**H0:** Delivery-time distributions are the same across all five cities.\n\n")
    file.write("**H1:** At least one city has a different delivery-time distribution.\n\n")
    file.write("**Significance level:** 0.05\n\n")
    file.write("Shapiro-Wilk normality tests were conducted for all five cities. All p-values were below 0.05, indicating non-normal distributions. Therefore, the Kruskal-Wallis test was selected.\n\n")

    for city, result in city_normality.items():
        file.write(f"- {city} Shapiro p-value: {result.pvalue:.3e}\n")

    file.write("\n")
    file.write(f"- Kruskal-Wallis statistic: {city_test_statistic:.4f}\n")
    file.write(f"- P-value: {city_test_pvalue:.4f}\n\n")

    file.write("City-wise median delivery times:\n\n")

    for city, median in city_medians.items():
        file.write(f"- {city}: {median:.2f} minutes\n")

    file.write("\nSince the p-value is greater than 0.05, we fail to reject the null hypothesis. There is insufficient evidence of a significant difference in delivery-time distributions across the five cities.\n\n")

    file.write("**Business interpretation:** Delivery times appear broadly comparable across the five cities. Other factors, such as weather and distance, may help explain delivery delays.\n\n")

    # Section 5.3: Payment Mode and Cancellation
    file.write("### 5.3 Chi-square Test: Payment Mode and Cancellation\n\n")

    file.write("**H0:** Payment mode and order cancellation are independent.\n\n")
    file.write("**H1:** Payment mode and order cancellation are associated.\n\n")
    file.write("**Significance level:** 0.05\n\n")
    file.write(f"Chi-square statistic: {chi2_stat:.4f}\n\n")
    file.write(f"Degrees of freedom: {chi2_dof}\n\n")
    file.write(f"P-value: {chi2_pvalue:.3e}\n\n")

    file.write("**Observed Frequency Table:**\n\n")
    file.write(observed.to_markdown() + "\n\n")

    file.write("**Expected Frequency Table:**\n\n")
    file.write(expected_table.round(2).to_markdown() + "\n\n")

    if chi2_pvalue < 0.05:
        file.write("Since the p-value is below 0.05, we reject H0. Payment mode and cancellation are significantly associated.\n\n")
    else:
        file.write("Since the p-value is greater than 0.05, we fail to reject H0. There is insufficient evidence of an association between payment mode and cancellation.\n\n")

    file.write("**Business interpretation:** Payment mode may be related to cancellation behaviour. However, association does not prove causation.\n\n")
    # Section 5.4: Confidence Interval
    file.write("### 5.4 95% Confidence Interval for Mean Delivery Time\n\n")

    file.write("**Formula:** Mean ± (1.96 × Standard Deviation / √n)\n\n")
    file.write(f"Mean delivery time: {sample_mean:.2f} minutes\n\n")
    file.write(f"95% Confidence Interval: {ci_lower:.2f} to {ci_upper:.2f} minutes\n\n")

    file.write("**Interpretation:** We are 95% confident that the population mean delivery time lies between 53.62 and 54.21 minutes, based on this sample.\n\n")
print("Audit report saved successfully!")
