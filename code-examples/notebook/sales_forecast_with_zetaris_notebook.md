# Store Sales Revenue Forecasting with Zetaris

## Machine Learning Pipeline using TPC-DS Data on AWS S3

---

## Table of Contents

1. [Overview](#overview)
2. [Business Objective](#business-objective)
3. [Prerequisites](#prerequisites)
4. [Data Setup](#data-setup)
5. [Notebook Cells Walkthrough](#notebook-cells-walkthrough)
6. [Expected Results](#expected-results)

---

## Overview

This guide demonstrates how to build an end-to-end **Store Sales Revenue Forecasting** machine learning pipeline using Zetaris with data stored in AWS S3. The pipeline uses the industry-standard **TPC-DS** (Transaction Processing Performance Council - Decision Support) benchmark dataset to predict retail store sales revenue using Linear Regression with Elastic Net regularization.

### What You Will Learn

- Loading and querying TPC-DS data from S3 through Zetaris
- Data integration across multiple dimension and fact tables
- Feature engineering for retail analytics
- Building and training ML models using PySpark MLlib
- Model evaluation and performance metrics interpretation
- Saving models and predictions for production use

---

## Business Objective

### Problem Statement

Retail businesses need accurate sales forecasting to:
- Optimize inventory management
- Plan staffing and resource allocation
- Make informed promotional decisions
- Improve financial planning and budgeting

### Solution Approach

This notebook demonstrates predicting **net sales revenue** (`ss_net_paid`) for store transactions using:

| Feature Category | Description |
|-----------------|-------------|
| **Temporal Features** | Year, month, quarter, day of week, weekend/holiday indicators |
| **Item Features** | Product pricing, wholesale cost, price-to-cost ratio, category, brand |
| **Store Features** | Store size (floor space), employee count, geography, state |
| **Promotional Features** | Discount status, marketing channels (TV, email, catalog) |
| **Transaction Features** | Quantity sold, discount amounts |

### Target Variable

- **`ss_net_paid`** (Net Sales Revenue): The actual amount paid by the customer after discounts

---

## Prerequisites

### 1. AWS S3 Setup

Ensure you have:
- Access to Zetaris public S3 bucket : s3://zetaris-public/tpcds_1g/sales/

### 2. Zetaris Configuration
- Zetaris instance running and accessible
- [Zetaris SQL Editor](https://kbase.zetaris.com/knowledge/sql-editor-overview) access
- [Zetaris Notebook](https://kbase.zetaris.com/knowledge/zeppelin-notebook-in-zetaris) access

---

## Data Setup

### Step 1: Setup TPC-DS Data

Use the data provided Zetaris public bucket: s3://zetaris-public/tpcds_1g/sales/

### Step 2: Configure S3 as Data Source using [Zetaris SQL Editor](https://kbase.zetaris.com/knowledge/sql-editor-overview)

```sql
    CREATE LIGHTNING DATABASE tpcds
```

### Step 3: Create Individual Tables using [Zetaris SQL Editor](https://kbase.zetaris.com/knowledge/sql-editor-overview)

```sql
-- create date_dim table
CREATE LIGHTNING FILESTORE TABLE date_dim FROM tpcds FORMAT PARQUET OPTIONS (
    PATH "s3a://zetaris-public/tpcds_1g/sales/date_dim.parquet",
    inferSchema "true",
    header "true",
    isS3BucketPublic "true"
);

-- create item table
CREATE LIGHTNING FILESTORE TABLE item FROM tpcds FORMAT PARQUET OPTIONS (
    PATH "s3a://zetaris-public/tpcds_1g/sales/item.parquet",
    inferSchema "true",
    header "true",
    isS3BucketPublic "true"
);

-- create promotion table
CREATE LIGHTNING FILESTORE TABLE promotion FROM tpcds FORMAT PARQUET OPTIONS (
    PATH "s3a://zetaris-public/tpcds_1g/sales/promotion.parquet",
    inferSchema "true",
    header "true",
    isS3BucketPublic "true"
);

-- create store table
CREATE LIGHTNING FILESTORE TABLE store FROM tpcds FORMAT PARQUET OPTIONS (
    PATH "s3a://PUBLIC_BUCKET/TPCDS_DATA/store.parquet",
    inferSchema "true",
    header "true",
    AWSACCESSKEYID "AWS_KEY_ID",
    AWSSECRETACCESSKEY "AWS_ACCESS_KEY"
);

-- create store_returns table
CREATE LIGHTNING FILESTORE TABLE store_returns FROM tpcds FORMAT PARQUET OPTIONS (
    PATH "s3a://zetaris-public/tpcds_1g/sales/store_returns.parquet",
    inferSchema "true",
    header "true",
    isS3BucketPublic "true"
);

-- create store_sales table
CREATE LIGHTNING FILESTORE TABLE store_sales FROM tpcds FORMAT PARQUET OPTIONS (
    PATH "s3a://zetaris-public/tpcds_1g/sales/store_sales.parquet",
    inferSchema "true",
    header "true",
    isS3BucketPublic "true"
);
```

### Step 4: Access Zetaris Notebook

Open Zeppelin notebook in Zetaris:
- **Reference**: [Zetaris Notebook](https://kbase.zetaris.com/knowledge/zeppelin-notebook-in-zetaris)

---

## Notebook Cells Walkthrough

### Cell 1: Environment Setup & Library Imports

**Purpose**: Initialize the Spark environment and import required libraries.

**What it does**:
- Imports PySpark SQL functions and ML libraries
- Imports Linear Regression, feature transformers, and evaluators
- Configures Spark for adaptive query execution
- Sets the catalog name (`TPCDS_DB`)

```python
# Import PySpark SQL functions and types

from pyspark.sql import functions as F

from pyspark.sql.types import DoubleType, IntegerType, StringType

from pyspark.sql.window import Window

from typing import List, Dict, Tuple


# Import ML libraries for linear regression

from pyspark.ml.regression import LinearRegression

from pyspark.ml.feature import VectorAssembler, StringIndexer, OneHotEncoder

from pyspark.ml import Pipeline

from pyspark.ml.evaluation import RegressionEvaluator

from pyspark.ml.tuning import ParamGridBuilder, CrossValidator


# Import additional utilities

import numpy as np

import pandas as pd

from datetime import datetime


# Set display options for better output readability

spark.conf.set("spark.sql.adaptive.enabled", "true")

spark.conf.set("spark.sql.adaptive.coalescePartitions.enabled", "true")


# Define catalog and schema paths for easy reference
# IMPORTANT: Replace with your Zetaris database namespace where you imported the 6 tables
# Example: If you created tables under "my_tpcds_db", use that name here

CATALOG = "YOUR_ZETARIS_DATABASE_NAME"  # e.g., "TPCDS_DB" or your custom namespace


print("✓ Libraries imported successfully")

print(f"✓ Spark version: {spark.version}")

print(f"✓ Working with catalog: {CATALOG}")
```

**Expected Output**:
```
✓ Libraries imported successfully
✓ Spark version: 3.x.x
✓ Working with catalog: YOUR_ZETARIS_DATABASE_NAME
```

---

### Cell 2: Load Base Tables

**Purpose**: Load the five TPC-DS tables required for the analysis.

**What it does**:
- Loads `store_sales` fact table (primary data source)
- Loads dimension tables: `date_dim`, `item`, `store`, `promotion`
- Validates data quality by checking for null values in join keys
- Reports record counts for each table

```python
# Load store_sales fact table (primary source for target variable)

print("Loading store_sales fact table...")

store_sales = spark.table(f"{CATALOG}.store_sales")

print(f" Records: {store_sales.count():,}")

print(f" Partitions: {store_sales.rdd.getNumPartitions()}")


# Load date_dim for temporal features

print("\nLoading date_dim dimension table...")

date_dim = spark.table(f"{CATALOG}.date_dim")

print(f" Records: {date_dim.count():,}")


# Load item table for product attributes and pricing

print("\nLoading item dimension table...")

item = spark.table(f"{CATALOG}.item")

print(f" Records: {item.count():,}")


# Load store table for store characteristics

print("\nLoading store dimension table...")

store = spark.table(f"{CATALOG}.store")

print(f" Records: {store.count():,}")


# Load promotion table for promotional indicators

print("\nLoading promotion dimension table...")

promotion = spark.table(f"{CATALOG}.promotion")

print(f" Records: {promotion.count():,}")


# Validate critical join keys for nulls

print("\n=== Data Quality Check: Null Values in Join Keys ===")

ss_null_check = store_sales.select(
    F.sum(F.when(F.col("ss_sold_date_sk").isNull(), 1).otherwise(0)).alias(
        "null_date_sk"
    ),
    F.sum(F.when(F.col("ss_item_sk").isNull(), 1).otherwise(0)).alias("null_item_sk"),
    F.sum(F.when(F.col("ss_store_sk").isNull(), 1).otherwise(0)).alias("null_store_sk"),
    F.sum(F.when(F.col("ss_promo_sk").isNull(), 1).otherwise(0)).alias("null_promo_sk"),
).collect()[0]


print(f" Null date_sk: {ss_null_check['null_date_sk']:,}")

print(f" Null item_sk: {ss_null_check['null_item_sk']:,}")

print(f" Null store_sk: {ss_null_check['null_store_sk']:,}")

print(f" Null promo_sk: {ss_null_check['null_promo_sk']:,}")


print("\n✓ All base tables loaded successfully")
```

**Expected Output** (TPC-DS 1GB scale):
```
Loading store_sales fact table...
 Records: ~2,880,000

Loading date_dim dimension table...
 Records: ~73,000

Loading item dimension table...
 Records: ~18,000

Loading store dimension table...
 Records: ~12

Loading promotion dimension table...
 Records: ~300

=== Data Quality Check: Null Values in Join Keys ===
 Null date_sk: X
 Null item_sk: 0
 Null store_sk: 0
 Null promo_sk: X (expected - not all sales have promotions)
```

---

### Cell 3: Data Integration (Star Schema Joins)

**Purpose**: Create an integrated dataset by joining fact and dimension tables.

**What it does**:
1. Filters `store_sales` for valid records (non-null, positive sales)
2. Joins with `date_dim` for temporal features (INNER JOIN)
3. Joins with `item` for product features (INNER JOIN)
4. Joins with `store` for store characteristics (INNER JOIN)
5. Joins with `promotion` for promotional indicators (LEFT JOIN - some sales have no promotions)

```python
# Start with store_sales and filter for valid records

print("Building integrated sales dataset...")


# Filter store_sales for non-null target and positive sales

sales_base = store_sales.filter(
    (F.col("ss_net_paid").isNotNull())
    & (F.col("ss_net_paid") > 0)
    & (F.col("ss_sold_date_sk").isNotNull())
)


print(f" Filtered sales records: {sales_base.count():,}")


# Join with date_dim for temporal features

print(" Joining with date_dim...")

sales_with_date = sales_base.join(
    date_dim, sales_base.ss_sold_date_sk == date_dim.d_date_sk, "inner"
).select(
    # Sales fact columns
    "ss_item_sk",
    "ss_store_sk",
    "ss_promo_sk",
    "ss_net_paid",  # Target variable
    "ss_quantity",  # Transaction quantity feature
    "ss_ext_discount_amt",
    "ss_coupon_amt",  # Discount features
    # Date dimension columns for temporal features
    "d_year",
    "d_moy",
    "d_qoy",
    "d_dow",
    "d_weekend",
    "d_holiday",
    "d_following_holiday",
)


# Join with item for pricing and category features

print(" Joining with item...")

sales_with_item = sales_with_date.join(
    item, sales_with_date.ss_item_sk == item.i_item_sk, "inner"
).select(
    sales_with_date["*"],
    # Item pricing features
    "i_current_price",
    "i_wholesale_cost",
    # Item category features
    "i_category",
    "i_brand",
    "i_class",
)


# Join with store for store characteristics

print(" Joining with store...")

sales_with_store = sales_with_item.join(
    store, sales_with_item.ss_store_sk == store.s_store_sk, "inner"
).select(
    sales_with_item["*"],
    # Store characteristic features
    "s_number_employees",
    "s_floor_space",
    "s_geography_class",
    "s_state",
)


# Left join with promotion (some sales may not have promotions)

print(" Joining with promotion...")

integrated_sales = sales_with_store.join(
    promotion, sales_with_store.ss_promo_sk == promotion.p_promo_sk, "left"
).select(
    sales_with_store["*"],
    # Promotion features (handle nulls for non-promotional sales)
    F.coalesce(F.col("p_discount_active"), F.lit("N")).alias("p_discount_active"),
    F.coalesce(F.col("p_channel_tv"), F.lit("N")).alias("p_channel_tv"),
    F.coalesce(F.col("p_channel_email"), F.lit("N")).alias("p_channel_email"),
    F.coalesce(F.col("p_channel_catalog"), F.lit("N")).alias("p_channel_catalog"),
)


# Cache the integrated dataset for performance

integrated_sales.cache()

final_count = integrated_sales.count()


print(f"\n✓ Integrated sales dataset created: {final_count:,} records")

print(f" Columns: {len(integrated_sales.columns)}")


# Display sample records

print("\nSample records:")

integrated_sales.show(5, truncate=False)
```

**Expected Output**:
```
Building integrated sales dataset...
 Filtered sales records: ~2,800,000
 Joining with date_dim...
 Joining with item...
 Joining with store...
 Joining with promotion...

✓ Integrated sales dataset created: ~2,500,000 records
 Columns: 22
```

---

### Cell 4: Feature Engineering

**Purpose**: Transform raw data into machine learning features.

**Features Created**:

| Category | Features | Transformation |
|----------|----------|----------------|
| **Target** | `target_sales_revenue` | Direct from `ss_net_paid` |
| **Temporal** | `year`, `month`, `quarter`, `day_of_week` | Cast to integer |
| **Temporal Binary** | `is_weekend`, `is_holiday`, `is_following_holiday` | Y/N → 1/0 |
| **Pricing** | `item_current_price`, `item_wholesale_cost` | Null → 0, cast to double |
| **Derived** | `price_to_cost_ratio` | `current_price / wholesale_cost` |
| **Store** | `store_employees`, `store_floor_space` | Null → 0, cast to integer |
| **Promotional** | `promo_discount_active`, `promo_channel_*` | Y/N → 1/0 |
| **Transaction** | `transaction_quantity`, `total_discount_amount` | Null → 0 |
| **Categorical** | `item_category`, `item_brand`, `item_class`, `store_geography_class`, `store_state` | Null → "Unknown" |

```python
# Feature Engineering: Create derived and transformed features

print("Engineering features from integrated dataset...")


# 1. TARGET VARIABLE: Direct use of ss_net_paid

print(" ✓ Target variable: ss_net_paid (net sales revenue)")


# 2. TEMPORAL SEASONALITY FEATURES: Convert to numeric and binary indicators

print(" → Creating temporal seasonality features...")

feature_df = integrated_sales.select(
    # Target variable
    F.col("ss_net_paid").cast(DoubleType()).alias("target_sales_revenue"),
    # Temporal features (already numeric from date_dim)
    F.col("d_year").cast(IntegerType()).alias("year"),
    F.col("d_moy").cast(IntegerType()).alias("month"),
    F.col("d_qoy").cast(IntegerType()).alias("quarter"),
    F.col("d_dow").cast(IntegerType()).alias("day_of_week"),
    # Binary temporal indicators (Y/N to 1/0)
    F.when(F.col("d_weekend") == "Y", 1).otherwise(0).alias("is_weekend"),
    F.when(F.col("d_holiday") == "Y", 1).otherwise(0).alias("is_holiday"),
    F.when(F.col("d_following_holiday") == "Y", 1)
    .otherwise(0)
    .alias("is_following_holiday"),
    # Keep raw features for further transformation
    "*",
)


# 3. ITEM PRICING FEATURES: Direct use and derived ratio

print(" → Creating item pricing features...")

feature_df = (
    feature_df.withColumn(
        "item_current_price",
        F.coalesce(F.col("i_current_price"), F.lit(0.0)).cast(DoubleType()),
    )
    .withColumn(
        "item_wholesale_cost",
        F.coalesce(F.col("i_wholesale_cost"), F.lit(0.0)).cast(DoubleType()),
    )
    .withColumn(
        "price_to_cost_ratio",
        F.when(
            F.col("item_wholesale_cost") > 0,
            F.col("item_current_price") / F.col("item_wholesale_cost"),
        ).otherwise(1.0),
    )
)


# 4. STORE CHARACTERISTICS: Numeric features

print(" → Creating store characteristic features...")

feature_df = feature_df.withColumn(
    "store_employees",
    F.coalesce(F.col("s_number_employees"), F.lit(0)).cast(IntegerType()),
).withColumn(
    "store_floor_space",
    F.coalesce(F.col("s_floor_space"), F.lit(0)).cast(IntegerType()),
)


# 5. PROMOTIONAL INDICATORS: Binary features

print(" → Creating promotional indicator features...")

feature_df = (
    feature_df.withColumn(
        "promo_discount_active",
        F.when(F.col("p_discount_active") == "Y", 1).otherwise(0),
    )
    .withColumn(
        "promo_channel_tv", F.when(F.col("p_channel_tv") == "Y", 1).otherwise(0)
    )
    .withColumn(
        "promo_channel_email", F.when(F.col("p_channel_email") == "Y", 1).otherwise(0)
    )
    .withColumn(
        "promo_channel_catalog",
        F.when(F.col("p_channel_catalog") == "Y", 1).otherwise(0),
    )
)


# 6. TRANSACTION QUANTITY: Direct numeric feature

print(" → Creating transaction quantity feature...")

feature_df = feature_df.withColumn(
    "transaction_quantity",
    F.coalesce(F.col("ss_quantity"), F.lit(0)).cast(IntegerType()),
)


# 7. DISCOUNT AMOUNT: Sum of extended discount and coupon

print(" → Creating total discount feature...")

feature_df = feature_df.withColumn(
    "total_discount_amount",
    (
        F.coalesce(F.col("ss_ext_discount_amt"), F.lit(0.0))
        + F.coalesce(F.col("ss_coupon_amt"), F.lit(0.0))
    ).cast(DoubleType()),
)


# 8. CATEGORICAL FEATURES: Keep for encoding

print(" → Preserving categorical features for encoding...")

feature_df = (
    feature_df.withColumn(
        "item_category", F.coalesce(F.col("i_category"), F.lit("Unknown"))
    )
    .withColumn("item_brand", F.coalesce(F.col("i_brand"), F.lit("Unknown")))
    .withColumn("item_class", F.coalesce(F.col("i_class"), F.lit("Unknown")))
    .withColumn(
        "store_geography_class",
        F.coalesce(F.col("s_geography_class"), F.lit("Unknown")),
    )
    .withColumn("store_state", F.coalesce(F.col("s_state"), F.lit("Unknown")))
)


print("\n✓ Feature engineering completed")

print(f" Total features created: {len(feature_df.columns)}")


# Display feature statistics

print("\nFeature statistics:")

feature_df.select(
    "target_sales_revenue",
    "item_current_price",
    "price_to_cost_ratio",
    "transaction_quantity",
    "total_discount_amount",
).describe().show()
```

**Expected Output**:
```
Engineering features from integrated dataset...
 ✓ Target variable: ss_net_paid (net sales revenue)
 → Creating temporal seasonality features...
 → Creating item pricing features...
 → Creating store characteristic features...
 → Creating promotional indicator features...
 → Creating transaction quantity feature...
 → Creating total discount feature...
 → Preserving categorical features for encoding...

✓ Feature engineering completed
 Total features created: 35+
```

---

### Cell 5: Data Quality Assessment & Cleaning

**Purpose**: Ensure data quality before model training.

**What it does**:
1. **Null Value Analysis**: Checks for nulls in key features
2. **Invalid Record Removal**: Filters out records with:
   - Null or zero target variable
   - Negative prices
   - Zero quantity
3. **Outlier Detection**: Uses IQR (Interquartile Range) method
   - Calculates Q1, Q3, and IQR for target variable
   - Removes extreme outliers (beyond 3×IQR)
4. **Statistics Reporting**: Shows mean, std, min, max of key features

**Outlier Formula**:
```
Lower Bound = Q1 - 3 × IQR
Upper Bound = Q3 + 3 × IQR
```

```python
# Data Quality Assessment and Cleaning


print("=== Data Quality Assessment ===")


# Check for null values in engineered features


print("\n1. Null Value Analysis:")


null_counts = feature_df.select(
    [
        F.sum(F.when(F.col(c).isNull(), 1).otherwise(0)).alias(c)
        for c in [
            "target_sales_revenue",
            "item_current_price",
            "transaction_quantity",
            "total_discount_amount",
            "store_employees",
            "store_floor_space",
        ]
    ]
)


null_counts.show()


# Remove records with null target or invalid values


print("\n2. Filtering invalid records...")


clean_df = feature_df.filter(
    (F.col("target_sales_revenue").isNotNull())
    & (F.col("target_sales_revenue") > 0)
    & (F.col("item_current_price") >= 0)
    & (F.col("transaction_quantity") > 0)
)


records_before = feature_df.count()


records_after = clean_df.count()


print(f" Records before: {records_before:,}")


print(f" Records after: {records_after:,}")


print(
    f" Records removed: {records_before - records_after:,} ({100*(records_before-records_after)/records_before:.2f}%)"
)


# Outlier detection using IQR method for target variable


print("\n3. Outlier Analysis (IQR method):")


quantiles = clean_df.approxQuantile("target_sales_revenue", [0.25, 0.75], 0.01)


Q1, Q3 = quantiles[0], quantiles[1]


IQR = Q3 - Q1


lower_bound = Q1 - 3 * IQR  # Using 3*IQR for outliers (more conservative)


upper_bound = Q3 + 3 * IQR


# Updated code block

print(f" Q1: $" + f"{Q1:.2f}")

print(f" Q3: $" + f"{Q3:.2f}")

print(f" IQR: $" + f"{IQR:.2f}")

print(f" Lower bound: $" + f"{lower_bound:.2f}")

print(f" Upper bound: $" + f"{upper_bound:.2f}")


# Count outliers


outlier_count = clean_df.filter(
    (F.col("target_sales_revenue") < lower_bound)
    | (F.col("target_sales_revenue") > upper_bound)
).count()


print(f" Outliers detected: {outlier_count:,} ({100*outlier_count/records_after:.2f}%)")


# Remove extreme outliers (keep moderate outliers for business reality)


modeling_df = clean_df.filter(
    (F.col("target_sales_revenue") >= lower_bound)
    & (F.col("target_sales_revenue") <= upper_bound)
)


final_records = modeling_df.count()


print(f" Records after outlier removal: {final_records:,}")


# Calculate basic statistics for key features


print("\n4. Feature Statistics:")


modeling_df.select(
    F.mean("target_sales_revenue").alias("avg_revenue"),
    F.stddev("target_sales_revenue").alias("std_revenue"),
    F.min("target_sales_revenue").alias("min_revenue"),
    F.max("target_sales_revenue").alias("max_revenue"),
    F.mean("transaction_quantity").alias("avg_quantity"),
    F.mean("total_discount_amount").alias("avg_discount"),
).show()


# Cache the cleaned modeling dataset


modeling_df.cache()


print("\n✓ Data quality assessment completed")


print(f"✓ Final modeling dataset: {final_records:,} records")
```

**Expected Output**:
```
=== Data Quality Assessment ===

1. Null Value Analysis:
   [Shows null counts - should be 0 after feature engineering]

2. Filtering invalid records...
 Records before: ~2,500,000
 Records after: ~2,400,000
 Records removed: ~100,000 (X%)

3. Outlier Analysis (IQR method):
 Q1: $X.XX
 Q3: $X.XX
 IQR: $X.XX
 Lower bound: $X.XX
 Upper bound: $X.XX
 Outliers detected: X,XXX (X%)
 Records after outlier removal: ~2,300,000

✓ Data quality assessment completed
✓ Final modeling dataset: X,XXX,XXX records
```

---

### Cell 6: Categorical Feature Encoding

**Purpose**: Convert categorical variables to numeric format for ML algorithms.

**Encoding Pipeline**:

1. **Data Cleaning**: Replace empty strings/nulls with 'UNKNOWN'
2. **StringIndexer**: Convert categorical strings to numeric indices
3. **OneHotEncoder**: Create binary dummy variables (with `dropLast=True` to avoid multicollinearity)
4. **VectorAssembler**: Combine all features into a single feature vector

**Categorical Features Encoded**:
- `item_category` (~11 unique values)
- `item_brand` (~713 unique values)
- `item_class` (~100 unique values)
- `store_geography_class` (~1-5 unique values)
- `store_state` (~1-50 unique values)

**Numeric Features** (18 total):
- Temporal: `year`, `month`, `quarter`, `day_of_week`, `is_weekend`, `is_holiday`, `is_following_holiday`
- Pricing: `item_current_price`, `item_wholesale_cost`, `price_to_cost_ratio`
- Store: `store_employees`, `store_floor_space`
- Promotional: `promo_discount_active`, `promo_channel_tv`, `promo_channel_email`, `promo_channel_catalog`
- Transaction: `transaction_quantity`, `total_discount_amount`

```python
# Categorical Feature Encoding Pipeline

print("=== Categorical Feature Encoding ===")

# Define categorical columns to encode
categorical_cols = [
    'item_category',
    'item_brand',
    'item_class',
    'store_geography_class',
    'store_state'
]

print(f"\nCategorical features to encode: {len(categorical_cols)}")
for col in categorical_cols:
    distinct_count = modeling_df.select(col).distinct().count()
    print(f" - {col}: {distinct_count} unique values")

# Replace empty strings and nulls with placeholder in categorical columns
print("\n0. Cleaning categorical columns (replacing empty strings/nulls)...")
cleaned_df = modeling_df
for col in categorical_cols:
    cleaned_df = cleaned_df.withColumn(
        col,
        F.when(
            (F.col(col).isNull()) | (F.trim(F.col(col)) == ''),
            'UNKNOWN'
        ).otherwise(F.col(col))
    )

# Create StringIndexer stages for each categorical column
print("\n1. Creating StringIndexer stages...")
indexers = [
    StringIndexer(
        inputCol=col,
        outputCol=f"{col}_index",
        handleInvalid='keep'  # Keep unknown categories in test set
    )
    for col in categorical_cols
]

# Create OneHotEncoder stages for indexed columns
print("2. Creating OneHotEncoder stages...")
indexed_cols = [f"{col}_index" for col in categorical_cols]
encoded_cols = [f"{col}_encoded" for col in categorical_cols]

# Create individual OneHotEncoder for each categorical column
encoders = [
    OneHotEncoder(
        inputCol=f"{col}_index",
        outputCol=f"{col}_encoded",
        handleInvalid='keep',  # Handle unknown categories
        dropLast=True  # Drop last category to avoid multicollinearity
    )
    for col in categorical_cols
]

# Define numeric feature columns
print("\n3. Defining numeric feature columns...")
numeric_cols = [
    # Temporal features
    'year', 'month', 'quarter', 'day_of_week',
    'is_weekend', 'is_holiday', 'is_following_holiday',
    # Item pricing features
    'item_current_price', 'item_wholesale_cost', 'price_to_cost_ratio',
    # Store characteristics
    'store_employees', 'store_floor_space',
    # Promotional indicators
    'promo_discount_active', 'promo_channel_tv',
    'promo_channel_email', 'promo_channel_catalog',
    # Transaction features
    'transaction_quantity', 'total_discount_amount'
]

print(f" Numeric features: {len(numeric_cols)}")

# Create VectorAssembler to combine all features
print("\n4. Creating feature vector assembler...")
all_feature_cols = numeric_cols + encoded_cols

assembler = VectorAssembler(
    inputCols=all_feature_cols,
    outputCol='features',
    handleInvalid='skip'  # Skip rows with invalid values
)

# Build the preprocessing pipeline
print("\n5. Building preprocessing pipeline...")
preprocessing_stages = indexers + encoders + [assembler]
preprocessing_pipeline = Pipeline(stages=preprocessing_stages)

# Fit the pipeline on the cleaned data
print("\n6. Fitting preprocessing pipeline...")
preprocessing_model = preprocessing_pipeline.fit(cleaned_df)

# Transform the data
print("7. Transforming data with fitted pipeline...")
feature_vector_df = preprocessing_model.transform(cleaned_df)

# Select only necessary columns for modeling
final_feature_df = feature_vector_df.select(
    'target_sales_revenue',
    'features'
).withColumnRenamed('target_sales_revenue', 'label')

# Cache the feature vector dataset
final_feature_df.cache()
feature_count = final_feature_df.count()

print(f"\n✓ Feature encoding completed")
print(f" Total records with features: {feature_count:,}")
print(f" Feature vector size: {len(all_feature_cols)} features")

# Display sample of feature vectors
print("\nSample feature vectors:")
final_feature_df.show(5, truncate=False)
```

**Expected Output**:
```
=== Categorical Feature Encoding ===

Categorical features to encode: 5
 - item_category: 11 unique values
 - item_brand: 713 unique values
 - item_class: 100 unique values
 - store_geography_class: 1 unique values
 - store_state: 1 unique values

0. Cleaning categorical columns...
1. Creating StringIndexer stages...
2. Creating OneHotEncoder stages...
3. Defining numeric feature columns...
 Numeric features: 18
4. Creating feature vector assembler...
5. Building preprocessing pipeline...
6. Fitting preprocessing pipeline...
7. Transforming data with fitted pipeline...

✓ Feature encoding completed
 Total records with features: X,XXX,XXX
 Feature vector size: 23 features
```

---

### Cell 7: Train-Test Split

**Purpose**: Split data into training and test sets for model validation.

**Configuration**:
- **Split Ratio**: 80% training, 20% test
- **Random Seed**: 42 (for reproducibility)

**Validation Checks**:
- Compares distribution statistics (mean, std, min, max) between train and test sets
- Ensures similar distributions to avoid data leakage

```python
# Train-Test Split with Validation

print("=== Train-Test Data Split ===")

# Set random seed for reproducibility
RANDOM_SEED = 42

# Perform 80-20 train-test split
print("\n1. Splitting data (80% train, 20% test)...")
train_df, test_df = final_feature_df.randomSplit([0.8, 0.2], seed=RANDOM_SEED)

# Cache both datasets for performance
train_df.cache()
test_df.cache()

# Get counts
train_count = train_df.count()
test_count = test_df.count()
total_count = train_count + test_count

print(f"\n2. Split Statistics:")
print(f" Training set: {train_count:,} records ({100*train_count/total_count:.1f}%)")
print(f" Test set: {test_count:,} records ({100*test_count/total_count:.1f}%)")
print(f" Total: {total_count:,} records")

# Validate distribution of target variable in both sets
print("\n3. Target Variable Distribution:")
train_stats = train_df.select(
    F.mean('label').alias('mean'),
    F.stddev('label').alias('stddev'),
    F.min('label').alias('min'),
    F.max('label').alias('max')
).collect()[0]

test_stats = test_df.select(
    F.mean('label').alias('mean'),
    F.stddev('label').alias('stddev'),
    F.min('label').alias('min'),
    F.max('label').alias('max')
).collect()[0]

print("\n Training Set:")
print(" Mean: $" + f"{train_stats['mean']:.2f}")
print(" Std Dev: $" + f"{train_stats['stddev']:.2f}")
print(" Min: $" + f"{train_stats['min']:.2f}")
print(" Max: $" + f"{train_stats['max']:.2f}")

print("\n Test Set:")
print(" Mean: $" + f"{test_stats['mean']:.2f}")
print(" Std Dev: $" + f"{test_stats['stddev']:.2f}")
print(" Min: $" + f"{test_stats['min']:.2f}")
print(" Max: $" + f"{test_stats['max']:.2f}")

# Calculate distribution similarity
mean_diff = abs(train_stats['mean'] - test_stats['mean']) / train_stats['mean'] * 100
std_diff = abs(train_stats['stddev'] - test_stats['stddev']) / train_stats['stddev'] * 100

print(f"\n4. Distribution Similarity:")
print(f" Mean difference: {mean_diff:.2f}%")
print(f" Std Dev difference: {std_diff:.2f}%")

if mean_diff < 5 and std_diff < 10:
    print(" ✓ Train-test distributions are well-balanced")
else:
    print(" ⚠ Warning: Train-test distributions show some variance")

print("\n✓ Train-test split completed successfully")
```

**Expected Output**:
```
=== Train-Test Data Split ===

1. Splitting data (80% train, 20% test)...

2. Split Statistics:
 Training set: ~1,840,000 records (80.0%)
 Test set: ~460,000 records (20.0%)
 Total: ~2,300,000 records

3. Target Variable Distribution:

 Training Set:
 Mean: $XX.XX
 Std Dev: $XX.XX
 Min: $X.XX
 Max: $XXX.XX

 Test Set:
 Mean: $XX.XX
 Std Dev: $XX.XX
 Min: $X.XX
 Max: $XXX.XX

4. Distribution Similarity:
 Mean difference: X.XX%
 Std Dev difference: X.XX%
 ✓ Train-test distributions are well-balanced

✓ Train-test split completed successfully
```

---

### Cell 8: Model Training

**Purpose**: Train a Linear Regression model with Elastic Net regularization.

**Model Configuration**:

| Parameter | Value | Description |
|-----------|-------|-------------|
| `maxIter` | 100 | Maximum optimization iterations |
| `regParam` | 0.01 | Regularization strength (L2 penalty) |
| `elasticNetParam` | 0.5 | Mix of L1 and L2 (0.5 = equal blend) |
| `tol` | 1e-6 | Convergence tolerance |
| `standardization` | True | Standardize features before training |
| `fitIntercept` | True | Include intercept term |
| `solver` | auto | Automatic solver selection |

**Why Elastic Net?**
- Combines L1 (Lasso) and L2 (Ridge) regularization
- L1 helps with feature selection (sparse coefficients)
- L2 helps with multicollinearity
- Prevents overfitting on high-dimensional data

```python
# Linear Regression Model Training

print("=== Linear Regression Model Training ===")

# Initialize Linear Regression with regularization
print("\n1. Configuring Linear Regression model...")
lr = LinearRegression(
    featuresCol='features',
    labelCol='label',
    predictionCol='prediction',
    maxIter=100,  # Maximum iterations for convergence
    regParam=0.01,  # Regularization parameter (L2 penalty)
    elasticNetParam=0.5,  # Elastic net mixing (0.5 = equal L1 and L2)
    tol=1e-6,  # Convergence tolerance
    standardization=True,  # Standardize features before training
    fitIntercept=True,  # Include intercept term
    solver='auto'  # Auto-select best solver
)

print(" Model Parameters:")
print(f" Max Iterations: {lr.getMaxIter()}")
print(f" Regularization Parameter: {lr.getRegParam()}")
print(f" Elastic Net Parameter: {lr.getElasticNetParam()}")
print(f" Standardization: {lr.getStandardization()}")

# Train the model
print("\n2. Training model on training set...")
start_time = datetime.now()

lr_model = lr.fit(train_df)

end_time = datetime.now()
training_duration = (end_time - start_time).total_seconds()

print(f" ✓ Training completed in {training_duration:.2f} seconds")

# Extract model summary
print("\n3. Model Training Summary:")
training_summary = lr_model.summary

print(f" Total Iterations: {training_summary.totalIterations}")
print(f" Objective History Length: {len(training_summary.objectiveHistory)}")

# Display convergence history (last 10 iterations)
if len(training_summary.objectiveHistory) > 0:
    print("\n Convergence History (last 10 iterations):")
    for i, obj_val in enumerate(training_summary.objectiveHistory[-10:]):
        print(f" Iteration {i+1}: {obj_val:.6f}")

# Model coefficients analysis
print("\n4. Model Coefficients:")
coefficients = lr_model.coefficients
intercept = lr_model.intercept

print(f" Total Features: {len(coefficients)}")
print(f" Intercept: {intercept:.4f}")
print(f" Non-zero Coefficients: {sum(1 for c in coefficients if abs(c) > 1e-6)}")

# Find top 10 most important features by absolute coefficient value
coef_array = coefficients.toArray()
top_indices = sorted(range(len(coef_array)), key=lambda i: abs(coef_array[i]), reverse=True)[:10]

print("\n Top 10 Features by Coefficient Magnitude:")
for idx in top_indices:
    print(f" Feature {idx}: {coef_array[idx]:.6f}")

# Training set metrics
print("\n5. Training Set Performance:")
print(" RMSE: $" + f"{training_summary.rootMeanSquaredError:.2f}")
print(f" R²: {training_summary.r2:.4f}")
print(" MAE: $" + f"{training_summary.meanAbsoluteError:.2f}")
print(f" Explained Variance: {training_summary.explainedVariance:.2f}")

print("\n✓ Model training completed successfully")
```

**Expected Output**:
```
=== Linear Regression Model Training ===

1. Configuring Linear Regression model...
 Model Parameters:
 Max Iterations: 100
 Regularization Parameter: 0.01
 Elastic Net Parameter: 0.5
 Standardization: True

2. Training model on training set...
 ✓ Training completed in X.XX seconds

3. Model Training Summary:
 Total Iterations: XX
 Objective History Length: XX

 Convergence History (last 10 iterations):
 Iteration 1: X.XXXXXX
 ...

4. Model Coefficients:
 Total Features: 23
 Intercept: X.XXXX
 Non-zero Coefficients: XX

 Top 10 Features by Coefficient Magnitude:
 Feature X: X.XXXXXX
 ...

5. Training Set Performance:
 RMSE: $XX.XX
 R²: 0.XXXX
 MAE: $XX.XX
 Explained Variance: X.XX

✓ Model training completed successfully
```

---

### Cell 9: Model Evaluation

**Purpose**: Evaluate model performance on the held-out test set.

**Metrics Calculated**:

| Metric | Description | Interpretation |
|--------|-------------|----------------|
| **RMSE** | Root Mean Squared Error | Average prediction error (penalizes large errors) |
| **MAE** | Mean Absolute Error | Average absolute prediction error |
| **R²** | Coefficient of Determination | Proportion of variance explained (0-1, higher is better) |
| **MAPE** | Mean Absolute Percentage Error | Average percentage error |

**Additional Analysis**:
- Predictions within tolerance bands ($10, $20, $30)
- Residual analysis (mean, std, min, max)
- Prediction quality distribution (Excellent/Good/Fair/Poor)
- Best and worst predictions inspection

```python
# Model Evaluation on Test Set

print("=== Model Evaluation on Test Set ===")

# Generate predictions on test set
print("\n1. Generating predictions on test set...")
predictions = lr_model.transform(test_df)

# Cache predictions for multiple evaluations
predictions.cache()
prediction_count = predictions.count()

print(f" Predictions generated: {prediction_count:,}")

# Initialize regression evaluators for different metrics
print("\n2. Calculating evaluation metrics...")

# RMSE (Root Mean Squared Error)
rmse_evaluator = RegressionEvaluator(
    labelCol='label',
    predictionCol='prediction',
    metricName='rmse'
)
rmse = rmse_evaluator.evaluate(predictions)

# R² (Coefficient of Determination)
r2_evaluator = RegressionEvaluator(
    labelCol='label',
    predictionCol='prediction',
    metricName='r2'
)
r2 = r2_evaluator.evaluate(predictions)

# MAE (Mean Absolute Error)
mae_evaluator = RegressionEvaluator(
    labelCol='label',
    predictionCol='prediction',
    metricName='mae'
)
mae = mae_evaluator.evaluate(predictions)

print("\n3. Test Set Performance Metrics:")
print(" RMSE: $" + f"{rmse:.2f}")
print(" MAE: $" + f"{mae:.2f}")
print(f" R²: {r2:.4f}")

# Calculate additional custom metrics
print("\n4. Additional Performance Metrics:")

# Calculate MAPE (Mean Absolute Percentage Error)
mape_df = predictions.withColumn(
    'abs_pct_error',
    F.abs((F.col('label') - F.col('prediction')) / F.col('label')) * 100
)
mape = mape_df.select(F.mean('abs_pct_error')).collect()[0][0]
print(f" MAPE: {mape:.2f}%")

# Calculate prediction accuracy within tolerance bands
for tolerance in [10, 20, 30]:
    within_tolerance = predictions.filter(
        F.abs(F.col('label') - F.col('prediction')) <= tolerance
    ).count()
    pct_within = 100 * within_tolerance / prediction_count
    print(" Predictions within $" + f"{tolerance}: {pct_within:.1f}%")

# Residual analysis
print("\n5. Residual Analysis:")
residuals = predictions.withColumn(
    'residual',
    F.col('label') - F.col('prediction')
).withColumn(
    'abs_residual',
    F.abs(F.col('residual'))
)

residual_stats = residuals.select(
    F.mean('residual').alias('mean_residual'),
    F.stddev('residual').alias('std_residual'),
    F.min('residual').alias('min_residual'),
    F.max('residual').alias('max_residual')
).collect()[0]

print(" Mean Residual: $" + f"{residual_stats['mean_residual']:.2f}")
print(" Std Dev Residual: $" + f"{residual_stats['std_residual']:.2f}")
print(" Min Residual: $" + f"{residual_stats['min_residual']:.2f}")
print(" Max Residual: $" + f"{residual_stats['max_residual']:.2f}")

# Identify prediction quality segments
print("\n6. Prediction Quality Distribution:")
quality_dist = predictions.withColumn(
    'abs_error',
    F.abs(F.col('label') - F.col('prediction'))
).withColumn(
    'error_band',
    F.when(F.col('abs_error') <= 10, 'Excellent (<$10)')
    .when(F.col('abs_error') <= 25, 'Good ($10-$25)')
    .when(F.col('abs_error') <= 50, 'Fair ($25-$50)')
    .otherwise('Poor (>$50)')
).groupBy('error_band').count().orderBy('error_band')

quality_dist.show(truncate=False)

# Sample predictions for inspection
print("\n7. Sample Predictions (Best and Worst):")
print("\n Best Predictions (lowest error):")
predictions.withColumn(
    'abs_error',
    F.abs(F.col('label') - F.col('prediction'))
).orderBy('abs_error').select(
    'label', 'prediction', 'abs_error'
).show(5)

print("\n Worst Predictions (highest error):")
predictions.withColumn(
    'abs_error',
    F.abs(F.col('label') - F.col('prediction'))
).orderBy(F.desc('abs_error')).select(
    'label', 'prediction', 'abs_error'
).show(5)

print("\n✓ Model evaluation completed")
```

**Expected Output**:
```
=== Model Evaluation on Test Set ===

1. Generating predictions on test set...
 Predictions generated: ~460,000

2. Calculating evaluation metrics...

3. Test Set Performance Metrics:
 RMSE: $XX.XX
 MAE: $XX.XX
 R²: 0.XXXX

4. Additional Performance Metrics:
 MAPE: XX.XX%
 Predictions within $10: XX.X%
 Predictions within $20: XX.X%
 Predictions within $30: XX.X%

5. Residual Analysis:
 Mean Residual: $X.XX (should be near 0)
 Std Dev Residual: $XX.XX
 Min Residual: -$XXX.XX
 Max Residual: $XXX.XX

6. Prediction Quality Distribution:
+------------------+-------+
|error_band        |count  |
+------------------+-------+
|Excellent (<$10)  |XXXXXX |
|Good ($10-$25)    |XXXXXX |
|Fair ($25-$50)    |XXXXXX |
|Poor (>$50)       |XXXXXX |
+------------------+-------+

✓ Model evaluation completed
```

---

### Cell 10: Save Model & Results

**Purpose**: Persist the trained model and results for production use.

**Artifacts Saved**:

| Artifact | Path | Format | Contents |
|----------|------|--------|----------|
| **Model** | `/tmp/store_sales_forecasting_lr_model` | Spark ML Model | Trained Linear Regression model |
| **Predictions** | `/tmp/store_sales_forecasting_predictions` | Parquet | Test set predictions with errors |
| **Metrics** | `/tmp/store_sales_forecasting_metrics` | Parquet | All performance metrics |

**Predictions Dataset Schema**:
- `label`: Actual sales revenue
- `prediction`: Model prediction
- `residual`: Actual - Predicted
- `abs_error`: Absolute error
- `pct_error`: Percentage error
- `prediction_date`: Timestamp
- `model_version`: Version identifier

```python
# Cell 11: Save Model and Results for Production Use

print("=== Saving Model and Predictions ===")

# Define output paths
MODEL_PATH = "/tmp/store_sales_forecasting_lr_model"
PREDICTIONS_PATH = "/tmp/store_sales_forecasting_predictions"
METRICS_PATH = "/tmp/store_sales_forecasting_metrics"

# 1. Save the trained Linear Regression model
print("\n1. Saving trained model...")
try:
    lr_model.write().overwrite().save(MODEL_PATH)
    print(f" ✓ Model saved to: {MODEL_PATH}")
except Exception as e:
    print(f" ✗ Error saving model: {str(e)}")

# 2. Save predictions with additional metadata
print("\n2. Saving predictions dataset...")
predictions_output = predictions.select(
    'label',
    'prediction',
    (F.col('label') - F.col('prediction')).alias('residual'),
    F.abs(F.col('label') - F.col('prediction')).alias('abs_error'),
    (F.abs(F.col('label') - F.col('prediction')) / F.col('label') * 100).alias('pct_error')
).withColumn(
    'prediction_date',
    F.current_timestamp()
).withColumn(
    'model_version',
    F.lit('v1.0_lr_elastic_net')
)

try:
    predictions_output.write.mode('overwrite').parquet(PREDICTIONS_PATH)
    print(f" ✓ Predictions saved to: {PREDICTIONS_PATH}")
    print(f" Records saved: {predictions_output.count():,}")
except Exception as e:
    print(f" ✗ Error saving predictions: {str(e)}")

# 3. Create and save model performance metrics summary
print("\n3. Saving model metrics summary...")

# FIXED: Cast all numeric values to float to ensure type consistency
# This prevents the DoubleType/LongType merge error
metrics_data = [
    ('rmse', float(rmse)),
    ('mae', float(mae)),
    ('r2', float(r2)),
    ('mape', float(mape)),
    ('train_rmse', float(training_summary.rootMeanSquaredError)),
    ('train_r2', float(training_summary.r2)),
    ('train_mae', float(training_summary.meanAbsoluteError)),
    ('total_iterations', float(training_summary.totalIterations)),  # Cast to float
    ('training_duration_seconds', float(training_duration)),
    ('train_records', float(train_count)),  # Cast to float
    ('test_records', float(test_count)),  # Cast to float
    ('num_features', float(len(coefficients))),  # Cast to float
    ('non_zero_coefficients', float(sum(1 for c in coefficients if abs(c) > 1e-6))),  # Cast to float
    ('model_intercept', float(intercept)),
    ('regularization_param', float(lr.getRegParam())),
    ('elastic_net_param', float(lr.getElasticNetParam()))
]

# Define explicit schema to avoid type inference issues
from pyspark.sql.types import StructType, StructField, StringType, DoubleType

metrics_schema = StructType([
    StructField('metric_name', StringType(), False),
    StructField('metric_value', DoubleType(), False)
])

metrics_df = spark.createDataFrame(
    metrics_data,
    schema=metrics_schema
).withColumn(
    'evaluation_timestamp',
    F.current_timestamp()
).withColumn(
    'model_version',
    F.lit('v1.0_lr_elastic_net')
)

try:
    metrics_df.write.mode('overwrite').parquet(METRICS_PATH)
    print(f" ✓ Metrics saved to: {METRICS_PATH}")
except Exception as e:
    print(f" ✗ Error saving metrics: {str(e)}")

# 4. Display final summary
print("\n4. Model Deployment Summary:")
print("\n Model Information:")
print(f" Algorithm: Linear Regression with Elastic Net")
print(f" Features: {len(coefficients)}")
print(f" Training Records: {train_count:,}")
print(f" Test Records: {test_count:,}")
print(f" Training Duration: {training_duration:.2f} seconds")

print("\n Performance Metrics:")
print(" Test RMSE: $" + f"{rmse:.2f}")
print(" Test MAE: $" + f"{mae:.2f}")
print(f" Test R²: {r2:.4f}")
print(f" Test MAPE: {mape:.2f}%")

print("\n Saved Artifacts:")
print(f" Model: {MODEL_PATH}")
print(f" Predictions: {PREDICTIONS_PATH}")
print(f" Metrics: {METRICS_PATH}")

print("\n" + "="*60)
print("✓ LINEAR REGRESSION MODEL TRAINING AND DEPLOYMENT COMPLETE")
print("="*60)

# Display final metrics table
print("\n Final Metrics Summary:")
metrics_df.show(truncate=False)
```

**Expected Output**:
```
=== Saving Model and Predictions ===

1. Saving trained model...
 ✓ Model saved to: /tmp/store_sales_forecasting_lr_model

2. Saving predictions dataset...
 ✓ Predictions saved to: /tmp/store_sales_forecasting_predictions
 Records saved: ~460,000

3. Saving model metrics summary...
 ✓ Metrics saved to: /tmp/store_sales_forecasting_metrics

4. Model Deployment Summary:

 Model Information:
 Algorithm: Linear Regression with Elastic Net
 Features: 23
 Training Records: ~1,840,000
 Test Records: ~460,000
 Training Duration: X.XX seconds

 Performance Metrics:
 Test RMSE: $XX.XX
 Test MAE: $XX.XX
 Test R²: 0.XXXX
 Test MAPE: XX.XX%

 Saved Artifacts:
 Model: /tmp/store_sales_forecasting_lr_model
 Predictions: /tmp/store_sales_forecasting_predictions
 Metrics: /tmp/store_sales_forecasting_metrics

============================================================
✓ LINEAR REGRESSION MODEL TRAINING AND DEPLOYMENT COMPLETE
============================================================
```

---

## Expected Results

### Typical Performance Metrics

Based on TPC-DS 1GB data, expect results in these ranges:

| Metric | Typical Range | Interpretation |
|--------|---------------|----------------|
| **R²** | 0.3 - 0.6 | Model explains 30-60% of variance |
| **RMSE** | $15 - $40 | Average error magnitude |
| **MAE** | $10 - $30 | Median error magnitude |
| **MAPE** | 20% - 50% | Percentage error |


## References

- [TPC-DS Specification](http://www.tpc.org/tpcds/)
- [Zetaris SQL Editor](https://kbase.zetaris.com/knowledge/sql-editor-overview)
- [Zetaris Zeppelin Notebook Guide](https://kbase.zetaris.com/knowledge/zeppelin-notebook-in-zetaris)
