# M5 Retail Sales Forecasting: Scalable Benchmarking of Tree-Based Ensembles

## Project Overview
This project develops a high-performance forecasting system for the Walmart M5 dataset. Using PySpark and Databricks, the system processes over 60 million rows of data to predict intermittent retail demand.

The project benchmarks three primary machine learning architectures:
1. **Random Forest (Baseline):** A robust ensemble approach to establish a performance floor.
2. **LightGBM (Bayesian Tuned):** An optimized gradient boosting framework using Bayesian search for hyperparameter tuning.
3. **Two-Stage GBT (Advanced):** A sophisticated "Hurdle" model combining a classifier and a regressor to handle zero-inflated demand.

## Technical Architecture
* **Data Processing:** Distributed feature engineering using PySpark.
* **Feature Suite:** 7 and 28-day lags, rolling statistics (means/stdevs) across 7, 30, and 60-day windows, and SNAP/Event flags.
* **Modeling Pipeline:** Random Forest (50 trees), LightGBM (BayesSearchCV), and Two-Stage GBT (Classifier + Regressor).

## Environment Setup

### Platform Requirements
* **Platform:** Databricks (recommended) or a local Apache Spark 3.x cluster
* **Dependencies:** `pyspark.ml`, `lightgbm`, `scikit-optimize`, `pandas`

### Required Libraries
Before running the notebook, ensure the following imports are available in your environment:

```python
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.functions import when, col, avg, expr
from pyspark.sql.window import Window

from pyspark.ml.feature import StringIndexer, VectorAssembler
from pyspark.ml.classification import GBTClassifier
from pyspark.ml.regression import GBTRegressor, RandomForestRegressor
from pyspark.ml.evaluation import RegressionEvaluator
from pyspark.ml.functions import vector_to_array

import gc
import math
```

## Data Setup

### Step 1: Download the M5 Dataset
Download the **M5 Forecasting - Accuracy** dataset from Kaggle:
👉 https://www.kaggle.com/competitions/m5-forecasting-accuracy/data

You will need the following three CSV files:
* `sales_train_validation.csv` — daily unit sales per item per store (1,913 day columns)
* `calendar.csv` — date information, events, and SNAP flags per state
* `sell_prices.csv` — weekly sell prices per item per store

### Step 2: Upload Files to Databricks Volume
Upload the three CSV files to a Unity Catalog Volume in Databricks. In this project, the files are stored at:

```
/Volumes/my_catalog/my_schema/m5data/
```

To create the volume and upload files:
1. In Databricks, navigate to **Catalog** → select your catalog (e.g. `my_catalog`) → select your schema (e.g. `my_schema`).
2. Click **Create** → **Volume**, name it `m5data`, and create it as a Managed Volume.
3. Open the volume and upload all three CSV files using the **Upload** button.

> **Note:** If you use different catalog/schema/volume names, update the file paths in the notebook accordingly (see Step 4).

### Step 3: Initialize the Spark Session
The notebook starts by creating a Spark session configured for ML workloads:

```python
spark = SparkSession.builder \
    .appName("M5 Forecasting Project") \
    .config("spark.connect.ml.cacheSizeLimit", "2147483648") \
    .getOrCreate()
```

### Step 4: Load the CSV Files
The three raw CSV files are loaded into Spark DataFrames using `spark.read.csv` with headers and schema inference enabled:

```python
sales = spark.read.csv(
    "/Volumes/my_catalog/my_schema/m5data/sales_train_validation.csv",
    header=True,
    inferSchema=True
)

calendar = spark.read.csv(
    "/Volumes/my_catalog/my_schema/m5data/calendar.csv",
    header=True,
    inferSchema=True
)

prices = spark.read.csv(
    "/Volumes/my_catalog/my_schema/m5data/sell_prices.csv",
    header=True,
    inferSchema=True
)
```

> **If running outside Databricks:** replace the `/Volumes/...` paths with local paths (e.g. `"./data/sales_train_validation.csv"`) or a DBFS / cloud storage path (`dbfs:/...`, `s3://...`, `abfss://...`) depending on your environment.

### Step 5: Transform and Join the Data
The notebook then reshapes `sales` from wide to long format (unpivoting the 1,913 day columns into a single `sales` column), joins it with `calendar` on the `d` key, and enriches it with `prices` on `(store_id, item_id, wm_yr_wk)`. The resulting DataFrame, `final_sales`, contains approximately **58.3 million rows** and forms the foundation for all downstream feature engineering and modelling.

## How to Run the Project

1. **Open the notebook** `sales_forecasting_master_Final.ipynb` in Databricks (or any Spark-enabled Jupyter environment).
2. **Attach** the notebook to a cluster running Apache Spark 3.x.
3. **Verify the data paths** in the CSV-loading cell match your volume location.
4. **Run all cells in order** — the notebook flows sequentially through:
   - Data loading and reshaping
   - Feature engineering (lags, rolling statistics, SNAP, event flags, weekend flag)
   - Exploratory Data Analysis (EDA) with Plotly visualisations
   - Model training and evaluation (Random Forest → LightGBM → Two-Stage GBT)
5. **Review results** in the final evaluation cells, which report RMSE, MAE, and R² for each model.

## Key Results & Evaluation
The models were evaluated using Root Mean Squared Error (RMSE), Mean Absolute Error (MAE), and R-squared (R²).

| Model Architecture | RMSE | MAE | R² Score |
| :--- | :--- | :--- | :--- |
| Random Forest (Baseline) | 42.2360 | 13.5138 | 0.7565 |
| LightGBM (Bayesian Tuned) | 32.3563 | 11.6160 | 0.8717 |
| Two-Stage GBT (Full Features) | 30.0133 | 11.3221 | 0.8765 |

## Project Information
* **Course:** MSc Data Science
* **Academic Year:** 2025-2026
