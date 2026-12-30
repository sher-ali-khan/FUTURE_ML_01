from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
FEATURES_PATH = PROCESSED_DIR / "features_daily.csv"
OUT_CSV = PROCESSED_DIR / "forecast_output.csv"

TARGET = "daily_sales"
HORIZON_DAYS = 30
HISTORY_TAIL_DAYS = 90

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


def build_feature_row(next_date: pd.Timestamp, sales_history: list, promo_history: list) -> dict:
    s = pd.Series(sales_history, dtype="float64")
    p = pd.Series(promo_history, dtype="float64")

    row = {
        "year": int(next_date.year),
        "month": int(next_date.month),
        "day": int(next_date.day),
        "dayofweek": int(next_date.dayofweek),
        "weekofyear": int(next_date.isocalendar().week),
        "quarter": int(next_date.quarter),
        "is_weekend": int(next_date.dayofweek in (5, 6)),
        "sales_lag_1": float(s.iloc[-1]),
        "sales_lag_7": float(s.iloc[-7]),
        "sales_lag_14": float(s.iloc[-14]),
        "sales_lag_28": float(s.iloc[-28]),
        "sales_roll_mean_7": float(s.iloc[-7:].mean()),
        "sales_roll_std_7": float(s.iloc[-7:].std(ddof=1)),
        "sales_roll_mean_14": float(s.iloc[-14:].mean()),
        "sales_roll_std_14": float(s.iloc[-14:].std(ddof=1)),
        "sales_roll_mean_30": float(s.iloc[-30:].mean()),
        "sales_roll_std_30": float(s.iloc[-30:].std(ddof=1)),
        "prev_7d_sales_sum": float(s.iloc[-7:].sum()),
        "prev_30d_sales_sum": float(s.iloc[-30:].sum()),
        "promo_lag_1": float(p.iloc[-1]),
        "promo_roll_mean_7": float(p.iloc[-7:].mean()),
    }
    return row


def main():
    assert FEATURES_PATH.exists(), f"Missing {FEATURES_PATH}. Run Step 6 first."
    df = pd.read_csv(FEATURES_PATH, parse_dates=["date"]).sort_values("date").reset_index(drop=True)

    available_features = [c for c in FEATURE_COLS if c in df.columns]
    model = LinearRegression()
    model.fit(df[available_features], df[TARGET])

    sales_history = df[TARGET].astype(float).tolist()
    promo_col = "total_promotions" if "total_promotions" in df.columns else None
    promo_history = df[promo_col].astype(float).tolist() if promo_col else [0.0] * len(df)

    last_date = df["date"].max()
    forecast_rows = []

    for step in range(1, HORIZON_DAYS + 1):
        next_date = last_date + pd.Timedelta(days=step)
        feat_row = build_feature_row(next_date, sales_history, promo_history)
        X_next = pd.DataFrame([[feat_row[c] for c in available_features]], columns=available_features)

        pred_sales = float(model.predict(X_next)[0])
        pred_sales = max(0.0, pred_sales)  # Demand cannot be negative

        forecast_rows.append({
            "date": next_date,
            "record_type": "forecast_predicted",
            "sales": pred_sales,
            "model_used": "linear_regression",
        })

        # Recursive update: append predicted demand & hold last known promo level
        sales_history.append(pred_sales)
        promo_history.append(promo_history[-1])

    hist_tail = df.tail(HISTORY_TAIL_DAYS)[["date", TARGET]].copy()
    hist_tail["record_type"] = "historical_actual"
    hist_tail = hist_tail.rename(columns={TARGET: "sales"})
    hist_tail["model_used"] = "actual"
    hist_tail = hist_tail[["date", "record_type", "sales", "model_used"]]

    forecast_df = pd.DataFrame(forecast_rows)
    combined = pd.concat([hist_tail, forecast_df], ignore_index=True)
    combined.to_csv(OUT_CSV, index=False)

    print(f"[FORECAST] Fitted linear_regression on {len(df)} rows")
    print(f"[FORECAST] Horizon: {HORIZON_DAYS} days ({forecast_df['date'].min().date()} to {forecast_df['date'].max().date()})")
    print(f"[FORECAST] Total 30-day predicted sales: {forecast_df['sales'].sum():,.2f}")
    print(f"[FORECAST] Avg daily predicted sales  : {forecast_df['sales'].mean():,.2f}")
    print(f"[SAVED] {OUT_CSV}")
    print(forecast_df.head(7).to_string(index=False, float_format=lambda x: f"{x:,.2f}"))


if __name__ == "__main__":
    main()
