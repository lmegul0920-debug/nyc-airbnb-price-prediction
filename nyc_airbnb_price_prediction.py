"""
MINOR PROJECT: Predict New York City Airbnb Prices Using Linear Regression

Student: MEGUL L
Branch: AL
Submission Date: 12/12/2026

Dataset:
AB_NYC_2019.csv - New York City Airbnb Open Data (AB NYC)

How to run:
1. Download AB_NYC_2019.csv from:
   https://www.kaggle.com/datasets/dgomonov/new-york-city-airbnb-open-data
2. Keep this Python file and the CSV in the same folder.
3. Install dependencies:
   pip install pandas numpy matplotlib seaborn scikit-learn
4. Run:
   python nyc_airbnb_price_prediction.py
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    r2_score,
    mean_absolute_error,
    mean_squared_error,
)

DATA_FILE = "AB_NYC_2019.csv"
RANDOM_STATE = 42


def load_dataset():
    """Load the Airbnb CSV file from the project folder."""
    if not os.path.exists(DATA_FILE):
        print(f"ERROR: {DATA_FILE} was not found.")
        print("Download the dataset from:")
        print(
            "https://www.kaggle.com/datasets/"
            "dgomonov/new-york-city-airbnb-open-data"
        )
        print("Place AB_NYC_2019.csv in the same folder as this script.")
        sys.exit(1)

    data = pd.read_csv(DATA_FILE)
    print("\nDataset loaded successfully.")
    return data


def explore_data(data):
    """Step 1: Exploratory Data Analysis and data auditing."""
    print("\n" + "=" * 65)
    print("STEP 1: EXPLORATORY DATA ANALYSIS")
    print("=" * 65)

    print("\nDataset shape:", data.shape)
    print("\nColumn names:")
    print(data.columns.tolist())

    print("\nData types:")
    print(data.dtypes)

    numerical_columns = data.select_dtypes(include=np.number).columns.tolist()
    categorical_columns = data.select_dtypes(
        include=["object", "category"]
    ).columns.tolist()

    print("\nNumerical columns:")
    print(numerical_columns)

    print("\nCategorical columns:")
    print(categorical_columns)

    missing_values = pd.DataFrame({
        "Missing Count": data.isnull().sum(),
        "Missing Percentage": (data.isnull().mean() * 100).round(2),
    }).sort_values("Missing Percentage", ascending=False)

    print("\nMissing-value report:")
    print(missing_values.to_string())

    print("\nNumerical summary:")
    print(data.describe().to_string())


def clean_data(data):
    """Step 2: Handle missing values and remove irrelevant columns."""
    print("\n" + "=" * 65)
    print("STEP 2: DATA CLEANING")
    print("=" * 65)

    cleaned_data = data.copy()

    # Listings without recorded reviews have no monthly review rate.
    cleaned_data["reviews_per_month"] = (
        cleaned_data["reviews_per_month"].fillna(0)
    )

    # Remove identifiers, host text, date and high-cardinality neighbourhood.
    columns_to_drop = [
        "id",
        "name",
        "host_id",
        "host_name",
        "last_review",
        "neighbourhood",
    ]

    cleaned_data.drop(
        columns=[
            column for column in columns_to_drop
            if column in cleaned_data.columns
        ],
        inplace=True,
    )

    print("\nMissing values after cleaning:")
    print(cleaned_data.isnull().sum().to_string())
    print("\nShape after cleaning:", cleaned_data.shape)

    return cleaned_data


def treat_outliers(data):
    """Step 3: Visualize and treat price and minimum-night outliers."""
    print("\n" + "=" * 65)
    print("STEP 3: OUTLIER IDENTIFICATION AND TREATMENT")
    print("=" * 65)

    # Before-treatment boxplots.
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    sns.boxplot(x=data["price"], ax=axes[0])
    axes[0].set_title("Price Before Outlier Treatment")

    sns.boxplot(x=data["minimum_nights"], ax=axes[1])
    axes[1].set_title("Minimum Nights Before Treatment")

    plt.tight_layout()
    plt.savefig("outliers_before_treatment.png", dpi=300)
    plt.show()

    price_95th_percentile = data["price"].quantile(0.95)
    original_rows = len(data)

    # Remove non-positive prices, extreme prices and very long minimum stays.
    treated_data = data[
        (data["price"] > 0)
        & (data["price"] <= price_95th_percentile)
        & (data["minimum_nights"] < 365)
    ].copy()

    print(f"\n95th percentile price: ${price_95th_percentile:.2f}")
    print(f"Rows before treatment: {original_rows}")
    print(f"Rows after treatment: {len(treated_data)}")
    print(f"Rows removed: {original_rows - len(treated_data)}")

    # After-treatment histograms.
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    sns.histplot(treated_data["price"], bins=40, ax=axes[0])
    axes[0].set_title("Price After Outlier Treatment")

    sns.histplot(treated_data["minimum_nights"], bins=40, ax=axes[1])
    axes[1].set_title("Minimum Nights After Treatment")

    plt.tight_layout()
    plt.savefig("outliers_after_treatment.png", dpi=300)
    plt.show()

    return treated_data


def encode_features(data):
    """Step 4: One-hot encode the remaining categorical columns."""
    print("\n" + "=" * 65)
    print("STEP 4: FEATURE SELECTION AND ENCODING")
    print("=" * 65)

    print(
        "Unique neighbourhood values in original data:",
        data["neighbourhood"].nunique()
        if "neighbourhood" in data.columns else "Already removed",
    )

    categorical_columns = ["neighbourhood_group", "room_type"]

    encoded_data = pd.get_dummies(
        data,
        columns=categorical_columns,
        drop_first=True,
        dtype=int,
    )

    print("\nShape after encoding:", encoded_data.shape)
    print("\nEncoded columns:")
    print(encoded_data.columns.tolist())

    return encoded_data


def train_and_evaluate(data):
    """Steps 5 and 6: Split data, train Linear Regression and evaluate."""
    print("\n" + "=" * 65)
    print("STEP 5: FEATURE-TARGET SEPARATION AND DATA SPLIT")
    print("=" * 65)

    features = data.drop(columns=["price"])
    target = data["price"]

    x_train, x_test, y_train, y_test = train_test_split(
        features,
        target,
        test_size=0.20,
        random_state=RANDOM_STATE,
    )

    print("Training feature shape:", x_train.shape)
    print("Testing feature shape:", x_test.shape)

    print("\n" + "=" * 65)
    print("STEP 6: MODEL TRAINING AND EVALUATION")
    print("=" * 65)

    model = LinearRegression()
    model.fit(x_train, y_train)

    predictions = model.predict(x_test)

    r2 = r2_score(y_test, predictions)
    mae = mean_absolute_error(y_test, predictions)
    mse = mean_squared_error(y_test, predictions)
    rmse = np.sqrt(mse)

    print("\nMODEL PERFORMANCE")
    print("-" * 35)
    print(f"R-squared (R2): {r2:.4f}")
    print(f"Mean Absolute Error (MAE): ${mae:.2f}")
    print(f"Mean Squared Error (MSE): {mse:.2f}")
    print(f"Root Mean Squared Error (RMSE): ${rmse:.2f}")

    return model, y_test, predictions


def residual_analysis(y_test, predictions):
    """Step 7: Plot predictions and residuals; compare price groups."""
    print("\n" + "=" * 65)
    print("STEP 7: RESIDUAL ANALYSIS AND INTERPRETATION")
    print("=" * 65)

    # Actual versus predicted prices with a 45-degree reference line.
    plt.figure(figsize=(8, 6))
    plt.scatter(y_test, predictions, alpha=0.35)

    line_min = min(y_test.min(), predictions.min())
    line_max = max(y_test.max(), predictions.max())

    plt.plot(
        [line_min, line_max],
        [line_min, line_max],
        "r--",
        label="Perfect Prediction",
    )

    plt.xlabel("Actual Price (USD)")
    plt.ylabel("Predicted Price (USD)")
    plt.title("Actual vs Predicted Airbnb Prices")
    plt.legend()
    plt.tight_layout()
    plt.savefig("actual_vs_predicted.png", dpi=300)
    plt.show()

    # Residual plot.
    residuals = y_test - predictions

    plt.figure(figsize=(8, 5))
    plt.scatter(predictions, residuals, alpha=0.35)
    plt.axhline(0, color="red", linestyle="--")
    plt.xlabel("Predicted Price (USD)")
    plt.ylabel("Residual (Actual - Predicted)")
    plt.title("Residuals vs Predicted Prices")
    plt.tight_layout()
    plt.savefig("residual_plot.png", dpi=300)
    plt.show()

    # Compare average absolute error for cheaper and more expensive listings.
    results = pd.DataFrame({
        "Actual Price": y_test,
        "Predicted Price": predictions,
    })

    results["Absolute Error"] = (
        results["Actual Price"] - results["Predicted Price"]
    ).abs()

    median_price = results["Actual Price"].median()

    results["Price Group"] = np.where(
        results["Actual Price"] <= median_price,
        "Cheaper listings",
        "More expensive listings",
    )

    group_errors = results.groupby("Price Group")["Absolute Error"].agg(
        ["mean", "median", "count"]
    )

    print("\nAbsolute error comparison:")
    print(group_errors.to_string())

    better_group = group_errors["mean"].idxmin()
    print(f"\nLower average absolute error: {better_group}")

    print(
        "\nInterpretation: The group with the lower mean absolute error "
        "has better average prediction accuracy in dollar terms. "
        "Use the table above to state whether cheaper or more expensive "
        "listings are predicted more accurately."
    )


def main():
    print("=" * 65)
    print("PREDICT NEW YORK CITY AIRBNB PRICES USING LINEAR REGRESSION")
    print("Student: MEGUL L | Branch: AL")
    print("=" * 65)

    dataset = load_dataset()
    explore_data(dataset)

    cleaned_data = clean_data(dataset)
    treated_data = treat_outliers(cleaned_data)
    encoded_data = encode_features(treated_data)

    _, y_test, predictions = train_and_evaluate(encoded_data)
    residual_analysis(y_test, predictions)

    print("\nProject execution completed successfully.")
    print("Generated plot files are saved in the current folder.")


if __name__ == "__main__":
    main()
