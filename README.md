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

- `data/` – Contains generated datasets, processed datasets and reference data.
- `src/` – Contains reusable feature engineering and processing functions.
- `scripts/` – Contains Python scripts for Parts A, B and C.
- `reports/` – Stores analysis reports, evaluation results, charts and monitoring outputs.
- `models/` – Stores trained ETA and cancellation prediction models.
- `experiments/` – Stores model tuning and experiment records.
- `prompts/` – Contains prompts for ticket triage, retrieval-based answers and evaluation.
- `guardrails/` – Contains input, output and content safety guardrails.
- `chroma_db/` – Stores the persistent help-centre retrieval index.
- `api/` – Contains the FastAPI application and logging configuration.
- `mlops/` – Contains release gates, drift detection and Responsible AI audit scripts.
- `Dockerfile` – Defines the Docker image used to package the API.
- `.dockerignore` – Excludes unnecessary files from the Docker build.
- `requirements.txt` – Records the project Python dependencies.
- `requirements-api.txt` – Lists dependencies required by the API.
- `main.py` – Main project execution file.
- `README.md` – Project documentation.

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

## 9. Project Implementation – Parts A to E

### Part A – Data Preparation and Statistical Analysis

- Performed data cleaning, duplicate removal and missing-value imputation.
- Conducted exploratory data analysis and statistical tests.
- Prepared training and testing datasets.

### Part B – Machine Learning Models

- Developed a delivery-time regression model using XGBoost.
- Developed a cancellation-risk classification model using Logistic Regression.
- Compared models and evaluated performance.
- Used SHAP for model explainability.

### Part C – Customer Intelligence

- Performed customer segmentation using K-Means clustering.
- Conducted anomaly detection using multiple methods.
- Developed item-based collaborative filtering for restaurant recommendations.

### Part D – Customer Support Assistant

- Developed zero-shot and few-shot ticket classification.
- Built a ChromaDB help-centre retrieval index.
- Compared dense, BM25, hybrid and cross-encoder retrieval.
- Implemented grounded answers and similarity-based refusal.
- Added input, content and output guardrails.
- Evaluated the assistant using an evaluation rubric and human grading.

### Part E – Deployment and MLOps

- Developed a FastAPI application for delivery-time prediction.
- Packaged the API using Docker.
- Implemented data, model and output release gates.
- Added structured JSON logging.
- Implemented Population Stability Index (PSI) drift detection.
- Conducted group-level fairness checks and documented Responsible AI practices.

## 10. API Usage

The project provides a FastAPI application for delivery-time prediction.

### Available Endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/` | API information |
| GET | `/health` | Health check |
| POST | `/predict/eta` | Predict delivery time |

### Running the API Locally

Install the API dependencies:

```bash
pip install -r requirements-api.txt
```

Start the API:

```bash
python -m uvicorn api.main:app --host 127.0.0.1 --port 8001
```

Open the interactive API documentation:

`http://127.0.0.1:8001/docs`

Stop the running API using `Ctrl+C` in the terminal.

## 11. Docker Deployment

The API is packaged using Docker.

Build the Docker image:

```bash
docker build -t zomato-order-intelligence .
```

Run the container:

```bash
docker run -d --name zomato-api -p 8000:8000 zomato-order-intelligence
```

Open the API documentation:

`http://127.0.0.1:8000/docs`

Check running containers:

```bash
docker ps
```

Stop the container:

```bash
docker stop zomato-api
```

Remove the stopped container:

```bash
docker rm zomato-api
```

## 12. Model Evaluation and Monitoring

The project includes:

- Delivery-time model evaluation using RMSE, MAE and R-squared.
- Cancellation-risk evaluation using precision, recall, F1-score and PR-AUC.
- Release gates to check data quality, model quality and prediction validity.
- Structured JSON logs for API events.
- PSI-based drift analysis across numerical and categorical features.
- Group-level fairness evaluation across cities and payment methods.

## 13. Responsible AI and Limitations

Responsible AI considerations include:

- Transparency through model evaluation and SHAP explainability.
- Fairness monitoring across selected customer-related groups.
- Protection of customer information and sensitive data.
- Human oversight of cancellation-risk predictions.
- Input and output security guardrails.
- Recognition that the project uses synthetic data and requires further real-world validation.

Model predictions should support operational decisions and should not independently determine customer refund or support eligibility.

## 14. Key Project Technologies

- Python 3.12
- Pandas and NumPy
- Scikit-learn and XGBoost
## 15. Conclusion

The Zomato Order Intelligence Platform combines data preparation, machine learning, customer intelligence, retrieval-based customer support and MLOps practices. It demonstrates how AI and machine learning can support delivery operations, cancellation-risk analysis and customer service while considering monitoring, security, fairness and responsible use.