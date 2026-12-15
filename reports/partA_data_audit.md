# Part A Data Audit

## 1. Data Cleaning Audit

| Cleaning Step | Rows Remaining | Missing Values |
|---|---:|---:|
| Raw dataset | 12400 | 1245 |
| Step 1: Remove exact duplicate rows | 12000 | 1200 |
| Step 2: Standardise text fields | 12000 | 1440 |
| Step 3: Correct data types | 12000 | 1440 |
| Step 4: Remove impossible values | 11960 | 1437 |

Note: Missing values increased after standardisation because 240 'NA' entries in the weather column were converted into proper missing values (NaN).


## 2. Delivery Time and Cancellation Rate by City and Weather

| city      | weather    |   mean_delivery_time |   order_count |   cancellation_rate |
|:----------|:-----------|---------------------:|--------------:|--------------------:|
| Bengaluru | clear      |                51.68 |          1332 |                5.93 |
| Bengaluru | heavy_rain |                65.62 |           140 |               16.43 |
| Bengaluru | rain       |                57.99 |           420 |                5.24 |
| Delhi     | clear      |                51.39 |          1304 |                5.21 |
| Delhi     | heavy_rain |                64.71 |           149 |               13.42 |
| Delhi     | rain       |                57.21 |           409 |                4.65 |
| Hyderabad | clear      |                51.42 |          1249 |                5.68 |
| Hyderabad | heavy_rain |                65.84 |           119 |               11.76 |
| Hyderabad | rain       |                56.65 |           365 |                6.3  |
| Mumbai    | clear      |                51.5  |          1502 |                7.32 |
| Mumbai    | heavy_rain |                64.61 |           186 |               13.44 |
| Mumbai    | rain       |                58.15 |           431 |                7.42 |
| Pune      | clear      |                51.62 |          1372 |                5.1  |
| Pune      | heavy_rain |                67.69 |           162 |               16.05 |
| Pune      | rain       |                57.22 |           428 |                5.61 |

## 3. Percentage of Orders with Delivery Time Above 60 Minutes by City

| city      |   slow_orders |   total_orders |   percentage_above_60_min |
|:----------|--------------:|---------------:|--------------------------:|
| Bengaluru |           573 |           1892 |                     30.29 |
| Delhi     |           572 |           1862 |                     30.72 |
| Hyderabad |           506 |           1733 |                     29.2  |
| Mumbai    |           638 |           2119 |                     30.11 |
| Pune      |           589 |           1962 |                     30.02 |

## 4. Exploratory Data Analysis

### 4.1 Skewness Before and After Log Transformation

| Variable | Before Log Transformation | After Log Transformation |
|---|---:|---:|
| Delivery Time | 0.717 | -0.073 |
| Order Value | 10.578 | 0.674 |

### 4.2 Three Features Most Correlated with Delivery Time

| Feature | Correlation Coefficient |
|---|---:|
| distance_km | 0.782 |
| prep_time_min | 0.370 |
| rider_load | 0.191 |

### 4.3 Data Quality Assessment

| Quality Dimension | Identified Issues | Findings | Cleaning Action |
|---|---|---|---|
| Accuracy | Zero item counts and non-positive distances | 25 zero-item records and 15 non-positive-distance records | Identified during data-quality checks and addressed during cleaning |
| Completeness | Missing values in four columns | 1,491 missing-value occurrences after treating 'NA' as missing | Missing values handled through training-set imputation |
| Consistency | Inconsistent city names and date formats | 1,481 city values require standardisation; two date formats identified | Standardised city names and converted dates |
| Timeliness | Invalid or out-of-period timestamps | 0; all 12,400 timestamps are valid and within the required period | Validated timestamps against the required date range |


## 5. Hypothesis Testing

### 5.1 Clear Weather vs Rain

**H0:** Delivery-time distributions are the same for clear and rainy weather.

**H1:** Delivery-time distributions differ between clear and rainy weather.

**Significance level:** 0.05

Shapiro-Wilk normality test results:

- Clear weather p-value: 2.175e-09
- Rain weather p-value: 9.232e-06

Both p-values are below 0.05, indicating non-normal distributions. Therefore, the Mann-Whitney U test was selected.

- U statistic: 89128.5
- P-value: 3.996e-15
- Clear weather median: 48.50 minutes
- Rain median: 56.75 minutes

The p-value is below 0.05, so the null hypothesis is rejected. Delivery times differ significantly between clear and rainy weather. The rain sample has a higher median delivery time.

**Business interpretation:** Rainy weather may create delivery challenges and increase customer waiting times.

**Type I Error:** Rejecting a true null hypothesis, concluding that delivery times differ when they actually do not.

**Type II Error:** Failing to reject a false null hypothesis, missing a real difference in delivery times.

### 5.2 Delivery Time Across Five Cities

**H0:** Delivery-time distributions are the same across all five cities.

**H1:** At least one city has a different delivery-time distribution.

**Significance level:** 0.05

Shapiro-Wilk normality tests were conducted for all five cities. All p-values were below 0.05, indicating non-normal distributions. Therefore, the Kruskal-Wallis test was selected.

- Bengaluru Shapiro p-value: 4.114e-09
- Delhi Shapiro p-value: 4.151e-08
- Hyderabad Shapiro p-value: 1.174e-05
- Mumbai Shapiro p-value: 2.112e-07
- Pune Shapiro p-value: 2.122e-10

- Kruskal-Wallis statistic: 2.9936
- P-value: 0.5589

City-wise median delivery times:

- Bengaluru: 52.40 minutes
- Delhi: 52.00 minutes
- Hyderabad: 51.50 minutes
- Mumbai: 51.90 minutes
- Pune: 52.50 minutes

Since the p-value is greater than 0.05, we fail to reject the null hypothesis. There is insufficient evidence of a significant difference in delivery-time distributions across the five cities.

**Business interpretation:** Delivery times appear broadly comparable across the five cities. Other factors, such as weather and distance, may help explain delivery delays.

### 5.3 Chi-square Test: Payment Mode and Cancellation

**H0:** Payment mode and order cancellation are independent.

**H1:** Payment mode and order cancellation are associated.

**Significance level:** 0.05

Chi-square statistic: 182.2249

Degrees of freedom: 3

P-value: 2.917e-39

**Observed Frequency Table:**

| payment_mode   |    0 |   1 |
|:---------------|-----:|----:|
| card           | 1841 |  96 |
| cod            | 1574 | 247 |
| upi            | 4653 | 245 |
| wallet         |  874 |  38 |

**Expected Frequency Table:**

| payment_mode   |       0 |      1 |
|:---------------|--------:|-------:|
| card           | 1810.27 | 126.73 |
| cod            | 1701.86 | 119.14 |
| upi            | 4577.54 | 320.46 |
| wallet         |  852.33 |  59.67 |

Since the p-value is below 0.05, we reject H0. Payment mode and cancellation are significantly associated.

**Business interpretation:** Payment mode may be related to cancellation behaviour. However, association does not prove causation.

### 5.4 95% Confidence Interval for Mean Delivery Time

**Formula:** Mean ± (1.96 × Standard Deviation / √n)

Mean delivery time: 53.92 minutes

95% Confidence Interval: 53.62 to 54.21 minutes

**Interpretation:** We are 95% confident that the population mean delivery time lies between 53.62 and 54.21 minutes, based on this sample.

