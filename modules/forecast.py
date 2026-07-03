import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt

from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from sklearn.ensemble import RandomForestRegressor

from statsmodels.tsa.holtwinters import ExponentialSmoothing


print("############################")
print("THIS IS MY FORECAST FILE")
print("############################")

try:
    from xgboost import XGBRegressor
    xgb_available = True
except:
    xgb_available = False


def run_forecast(
        filepath,
        target_column=None
        ):

    # =========================
    # LOAD DATA
    # =========================

    df = pd.read_csv(filepath)
    print("=" * 60)
    print("FORECAST.PY")
    print("File:", filepath)
    print("Shape:", df.shape)
    print(df.isnull().sum())
    print("Total Missing:", df.isnull().sum().sum())
    print("=" * 60)

    print("DATASET SHAPE =", df.shape)
    print("MISSING VALUES BY COLUMN")
    print(df.isnull().sum())
    print("TOTAL MISSING =",
          df.isnull().sum().sum())
    print("DUPLICATES =",
          df.duplicated().sum())
    
    print("ROW 0")
    print(df.iloc[0])
    
    print("NULL COUNT 1 =", df.isnull().sum().sum())

    df.columns = df.columns.str.strip()

    if len(df) > 5000:
        df = df.tail(5000)

    # =========================
    # AUTO DETECT DATE COLUMN
    # =========================

    date_col = None

    for col in df.columns:

        col_lower = col.lower()

        if (
            "date" in col_lower
            or "year" in col_lower
            or "month" in col_lower
            or "time" in col_lower
        ):
            date_col = col
            break

    if date_col is None:
        raise Exception("No Date/Time column detected.")
    
# =========================
# AUTO DETECT / USER SELECT TARGET COLUMN
# =========================
    numeric_cols = df.select_dtypes(
        include=np.number
        ).columns.tolist()
    if len(numeric_cols) == 0:
        raise Exception(
            "No numeric column found."
            )
    if target_column is None:
        target_col = max(
            numeric_cols,
            key=lambda x: df[x].nunique()
            )
    else:
        target_col = target_column

    # =========================
    # PREPROCESSING
    # =========================

    df[date_col] = pd.to_datetime(
        df[date_col],
        errors="coerce"
    )

    df = df.dropna(subset=[date_col])

    df = df.sort_values(date_col)
    
    print("=" * 50)
    print("Before fillna()")
    print(df.isnull().sum())
    print("Total =", df.isnull().sum().sum())
    print("=" * 50)


    print("ROW 0 AGAIN")
    print(df.iloc[0])
    
    print("NULL COUNT 2 =", df.isnull().sum().sum())

    # Missing values count
    missing_before = int(
        df.isnull().sum().sum()
    )
    print("Missing Before =", missing_before)

    # Fill missing values
    for col in numeric_cols:
        df[col] = df[col].fillna(
            df[col].mean()
        )
        
    missing_after = int(
        df.isnull().sum().sum()
        )
    print("Missing After =", missing_after)
    missing_fixed = (
        missing_before - missing_after
        )
    print("Missing Fixed =", missing_fixed)

    # Duplicate count
    duplicates_before = int(
        df.duplicated().sum()
    )

    print("Duplicates Before =", duplicates_before)

    df = df.drop_duplicates()

    duplicates_after = int(
        df.duplicated().sum()
        )
    duplicates_removed = (
        duplicates_before - duplicates_after
        )
    print("Duplicates Removed =", duplicates_removed)

    # Outlier removal
    before_rows = len(df)

    Q1 = df[target_col].quantile(0.25)
    Q3 = df[target_col].quantile(0.75)

    IQR = Q3 - Q1

    lower = Q1 - (1.5 * IQR)
    upper = Q3 + (1.5 * IQR)

    df = df[
        (df[target_col] >= lower)
        &
        (df[target_col] <= upper)
    ]

    outliers_removed = (
        before_rows - len(df)
    )

    if len(df) < 10:
        raise Exception(
            "Dataset must contain at least 10 rows."
        )

    # =========================
    # FEATURE ENGINEERING
    # =========================

    df["TimeIndex"] = np.arange(
        len(df)
    )

    # =========================
    # TRAIN TEST SPLIT
    # =========================

    train_size = int(
        len(df) * 0.8
    )

    train = df[:train_size]
    test = df[train_size:]

    X_train = train[["TimeIndex"]]
    y_train = train[target_col]

    X_test = test[["TimeIndex"]]
    y_test = test[target_col]

    # =========================
    # MODEL 1
    # LINEAR REGRESSION
    # =========================

    lr = LinearRegression()

    lr.fit(
        X_train,
        y_train
    )

    lr_pred = lr.predict(
        X_test
    )

    lr_rmse = np.sqrt(
        mean_squared_error(
            y_test,
            lr_pred
        )
    )

    # =========================
    # MODEL 2
    # EXPONENTIAL SMOOTHING
    # =========================

    try:

        exp_model = ExponentialSmoothing(
            train[target_col],
            trend="add"
        )

        exp_fit = exp_model.fit()

        exp_pred = exp_fit.forecast(
            len(test)
        )

        exp_rmse = np.sqrt(
            mean_squared_error(
                y_test,
                exp_pred
            )
        )

    except:

        exp_rmse = 999999

    # =========================
    # MODEL 3
    # RANDOM FOREST
    # =========================

    try:

        rf = RandomForestRegressor(
            n_estimators=100,
            random_state=42
        )

        rf.fit(
            X_train,
            y_train
        )

        rf_pred = rf.predict(
            X_test
        )

        rf_rmse = np.sqrt(
            mean_squared_error(
                y_test,
                rf_pred
            )
        )

    except:

        rf_rmse = 999999

    # =========================
    # MODEL 4
    # XGBOOST
    # =========================

    if xgb_available:

        try:

            xgb = XGBRegressor(
                n_estimators=200,
                max_depth=5,
                learning_rate=0.05,
                random_state=42,
                n_jobs=-1
            )

            xgb.fit(
                X_train,
                y_train
            )

            xgb_pred = xgb.predict(
                X_test
            )

            xgb_rmse = np.sqrt(
                mean_squared_error(
                    y_test,
                    xgb_pred
                )
            )

        except:

            xgb_rmse = 999999

    else:

        xgb_rmse = 999999

    # =========================
    # BEST MODEL
    # =========================

    scores = {
        "Linear Regression": lr_rmse,
        "Exponential Smoothing": exp_rmse,
        "Random Forest": rf_rmse,
        "XGBoost": xgb_rmse
    }

    best_model = min(
        scores,
        key=scores.get
    )

    # =========================
    # FUTURE FORECAST
    # =========================

    forecast_steps = 6

    future_index = np.arange(
        len(df),
        len(df) + forecast_steps
    )

    future_df = pd.DataFrame({
        "TimeIndex": future_index
    })

    if best_model == "Linear Regression":

        forecast_values = lr.predict(
            future_df
        )

    elif best_model == "Random Forest":

        forecast_values = rf.predict(
            future_df
        )

    elif best_model == "XGBoost":

        forecast_values = xgb.predict(
            future_df
        )

    else:

        full_model = ExponentialSmoothing(
            df[target_col],
            trend="add"
        )

        full_fit = full_model.fit()

        forecast_values = full_fit.forecast(
            forecast_steps
        )

    # =========================
    # CHART
    # =========================

    os.makedirs(
        "static/charts",
        exist_ok=True
    )

    plt.figure(figsize=(10, 5))

    plt.plot(
        df[target_col],
        label="Actual"
    )

    plt.plot(
        range(
            len(df),
            len(df) + forecast_steps
        ),
        forecast_values,
        label="Forecast"
    )

    plt.legend()

    plt.title(
        f"{target_col} Forecast"
    )

    chart_path = "static/charts/forecast.png"

    plt.savefig(chart_path)

    plt.close()
    
    print("FORECAST RESULT =")
    print({
        "missing_fixed": missing_fixed,
        "duplicates_removed": duplicates_before,
        "outliers_removed": outliers_removed
        })

    return {

        "date_column": date_col,

        "target_column": target_col,

        "missing_fixed": missing_fixed,

        "duplicates_removed": duplicates_removed,

        "outliers_removed": outliers_removed,

        "best_model": best_model,

        "lr_rmse": round(lr_rmse, 2),

        "exp_rmse": round(exp_rmse, 2),

        "rf_rmse": round(rf_rmse, 2),

        "xgb_rmse": round(xgb_rmse, 2),

        "forecast": [
            round(float(x), 2)
            for x in forecast_values
        ],

        "chart": chart_path

    }