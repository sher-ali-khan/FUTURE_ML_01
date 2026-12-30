from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
TRAIN_PATH = PROCESSED_DIR / "train_daily.csv"
TEST_PATH = PROCESSED_DIR / "test_daily.csv"

TARGET = "daily_sales"

FEATURE_COLS = [
    "year",
    "month",
    "day",
    "dayofweek",
    "weekofyear",
    "quarter",
    "is_weekend",
    "sales_lag_1",
    "sales_lag_7",
    "sales_lag_14",
    "sales_lag_28",
    "sales_roll_mean_7",
    "sales_roll_std_7",
    "sales_roll_mean_14",
    "sales_roll_std_14",
    "sales_roll_mean_30",
    "sales_roll_std_30",
    "prev_7d_sales_sum",
    "prev_30d_sales_sum",
    "promo_lag_1",
    "promo_roll_mean_7",
]


def main():
    assert TRAIN_PATH.exists() and TEST_PATH.exists(), "Run Step 7 first."
    train_df = pd.read_csv(TRAIN_PATH, parse_dates=["date"]).sort_values("date").reset_index(drop=True)
    test_df = pd.read_csv(TEST_PATH, parse_dates=["date"]).sort_values("date").reset_index(drop=True)

    available_features = [c for c in FEATURE_COLS if c in train_df.columns]
    X_train, y_train = train_df[available_features], train_df[TARGET]
    X_test, y_test = test_df[available_features], test_df[TARGET]

    preds = pd.DataFrame({
        "date": test_df["date"],
        "actual": y_test.values,
    })

    # 1. Naive baseline (yesterday's actual sales)
    preds["naive"] = test_df["sales_lag_1"].values

    # 2. Moving average baseline (prior 7-day rolling mean)
    preds["moving_avg_7"] = test_df["sales_roll_mean_7"].values

    # 3. Linear Regression
    lr = LinearRegression()
    lr.fit(X_train, y_train)
    preds["linear_regression"] = lr.predict(X_test)

    # 4. Decision Tree Regressor
    dt = DecisionTreeRegressor(max_depth=8, min_samples_leaf=10, random_state=42)
    dt.fit(X_train, y_train)
    preds["decision_tree"] = dt.predict(X_test)

    # 5. Random Forest Regressor
    rf = RandomForestRegressor(
        n_estimators=200,
        max_depth=14,
        min_samples_leaf=5,
        n_jobs=-1,
        random_state=42,
    )
    rf.fit(X_train, y_train)
    preds["random_forest"] = rf.predict(X_test)

    # 6. Time-series model: Holt-Winters Exponential Smoothing (weekly seasonality)
    hw_status = "skipped (statsmodels not installed)"
    try:
        from statsmodels.tsa.holtwinters import ExponentialSmoothing

        hw_model = ExponentialSmoothing(
            train_df[TARGET].astype(float),
            trend="add",
            seasonal="add",
            seasonal_periods=7,
            initialization_method="estimated",
        ).fit(optimized=True)
        preds["holt_winters"] = hw_model.forecast(steps=len(test_df)).values
        hw_status = "fitted (Holt-Winters additive, period=7)"
    except ImportError:
        print("[INFO] statsmodels not installed; skipping Holt-Winters in Step 8.")

    preds_out = PROCESSED_DIR / "test_predictions.csv"
    preds.to_csv(preds_out, index=False)

    model_cols = [c for c in preds.columns if c not in ("date", "actual")]
    summary = pd.DataFrame({
        "model": model_cols,
        "status": [
            hw_status if m == "holt_winters" else "fitted"
            for m in model_cols
        ],
        "test_rows": len(test_df),
        "features_used": [
            0 if m in ("naive", "moving_avg_7", "holt_winters") else len(available_features)
            for m in model_cols
        ],
    })
    summary_out = PROCESSED_DIR / "step8_model_summary.csv"
    summary.to_csv(summary_out, index=False)

    print(f"[MODELS] Trained on {len(train_df)} rows | Evaluated on {len(test_df)} rows")
    print(f"[MODELS] Features used ({len(available_features)}): {available_features}")
    print(f"[MODELS] Holt-Winters status: {hw_status}")
    print(f"[MODELS] Saved: {preds_out}")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
