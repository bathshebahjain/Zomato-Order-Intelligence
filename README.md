# Zomato Order Intelligence Platform

## 1. Project Overview

This project uses Artificial Intelligence and Machine Learning to analyse food delivery operations and support better business decision-making.

The platform focuses on delivery time prediction, order cancellation risk prediction, customer segmentation, anomaly detection, restaurant recommendations and customer support assistance.

## 2. Dataset Overview

The project uses synthetic datasets generated using the Python generator provided in the capstone assignment. The datasets contain information about orders, customers, restaurants, customer interactions, support tickets and help-centre documents.

## 3. Data Dictionary

### 3.1 Orders Dataset (`orders.csv`)

| Column | Description |
|---|---|
| order_id | Unique order identifier |
| customer_id | Customer identifier |
| restaurant_id | Restaurant identifier |
| order_ts | Order date and time |
| city | Delivery city |
| items | Number of items in the order |
| order_value_inr | Order value in Indian rupees |
| distance_km | Delivery distance in kilometres |
| prep_time_min | Restaurant preparation time |
| rider_load | Rider workload |
| weather | Weather condition |
| payment_mode | Payment method |
| promo_used | Whether a promotion was used |
| delivery_time_min | Delivery time in minutes |
| cancelled | Order cancellation indicator |
| refund_issued | Refund indicator |

Processed training and testing datasets also contain `is_value_outlier`, which flags order-value outliers.

### 3.2 Customers Dataset (`customers.csv`)

| Column | Description |
|---|---|
| customer_id | Unique customer identifier |
| city | Customer city |
| monthly_orders | Number of monthly orders |
| avg_order_value_inr | Average order value |
| promo_share | Share of orders using promotions |
| late_night_share | Share of late-night orders |

### 3.3 Restaurants Dataset (`restaurants.csv`)

| Column | Description |
|---|---|
| restaurant_id | Unique restaurant identifier |
| cuisine | Restaurant cuisine type |
| rating | Restaurant rating |
| avg_prep_min | Average preparation time |
| price_tier | Restaurant price category |

### 3.4 Other CSV and JSON Datasets

| File | Description |
|---|---|
| anomaly_truth.csv | Contains order IDs associated with anomaly reference records |
| interactions.csv | Contains user IDs, restaurant IDs and ratings |
| tickets.csv | Contains customer support ticket IDs, text and categories |
| golden_set.json | Contains 16 reference questions and their expected document IDs |
| help_center.json | Contains 18 help-centre documents with document IDs and text |

## 4. Project Folder Structure

- `data/` – Contains generated datasets and processed data files.
- `src/` – Contains reusable Python functions for data cleaning and processing.
- `scripts/` – Contains scripts for executing project tasks.
- `reports/` – Stores analysis reports and project findings.
- `main.py` – Main project execution file.
- `README.md` – Project overview and documentation.

## 5. Data Processing Files

| File | Description |
|---|---|
| generate_data.py | Generates the synthetic project datasets |
| cleaning.py | Contains data loading, cleaning, outlier detection, imputation and merging functions |
| partA_clean_and_audit.py | Performs Part A data cleaning and statistical analysis |

## 6. Processed Dataset Files

| File | Description |
|---|---|
| train.csv | Training dataset after outlier detection |
| test.csv | Testing dataset after outlier detection |
| train_imputed.csv | Training dataset after missing-value imputation |
| test_imputed.csv | Testing dataset after missing-value imputation |
| train_merged.csv | Training dataset merged with customer and restaurant information |

## 7. Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- SciPy
- Git and GitHub
- Visual Studio Code

## 8. Project Objective

The overall objective is to develop an intelligent food delivery platform using data analysis and machine learning to improve operational efficiency, reduce cancellations, support delivery-time estimation and enhance customer experience.