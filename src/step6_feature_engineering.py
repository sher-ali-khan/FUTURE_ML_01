from pathlib import Path
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
DAILY_PATH = PROCESSED_DIR / "sales_daily.csv"
OUT_PATH = PROCESSED_DIR / "features_daily.csv"


def build_time_features(df: pd.DataFrame) -> pd.DataFrame:
    feat = df.sort_values("date").reset_index(drop=True).copy()
    feat["date"] = pd.to_datetime(feat["date"])

    # 1. Calendar features
    dt = feat["date"].dt
    feat["year"] = dt.year.astype("int16")
    feat["month"] = dt.month.astype("int8")
    feat["day"] = dt.day.astype("int8")
    feat["dayofweek"] = dt.dayofweek.astype("int8")          # Monday=0, Sunday=6
    feat["weekofyear"] = dt.isocalendar().week.astype("int16")
    feat["quarter"] = dt.quarter.astype("int8")
    feat["is_weekend"] = feat["dayofweek"].isin([5, 6]).astype("int8")

    # 2. Lag features (strictly past target values only)
    for lag in [1, 7, 14, 28]:
        feat[f"sales_lag_{lag}"] = feat["daily_sales"].shift(lag)

    # 3. Rolling statistics computed on sales_lag_1 (zero leakage from row t)
    shifted_sales = feat["daily_sales"].shift(1)
    for win in [7, 14, 30]:
        feat[f"sales_roll_mean_{win}"] = shifted_sales.rolling(window=win, min_periods=win).mean()
        feat[f"sales_roll_std_{win}"] = shifted_sales.rolling(window=win, min_periods=win).std()

    # 4. Previous-period sales (prior 7-day and prior 30-day totals, shifted by 1)
    feat["prev_7d_sales_sum"] = shifted_sales.rolling(window=7, min_periods=7).sum()
    feat["prev_30d_sales_sum"] = shifted_sales.rolling(window=30, min_periods=30).sum()

    # 5. Promotion context (shifted so current-day promo isn't leaked if unavailable at forecast time)
    if "total_promotions" in feat.columns:
        feat["promo_lag_1"] = feat["total_promotions"].shift(1)
        feat["promo_roll_mean_7"] = feat["total_promotions"].shift(1).rolling(window=7, min_periods=7).mean()

    # 6. Leakage guard: verify earliest rows have NaNs in lag/rolling columns as expected
    assert pd.isna(feat.loc[0, "sales_lag_1"]), "Leakage check failed on sales_lag_1"
    assert pd.isna(feat.loc[29, "sales_roll_mean_30"]), "Leakage check failed on sales_roll_mean_30"

    return feat


def main():
    assert DAILY_PATH.exists(), f"Missing {DAILY_PATH}. Run Step 4 first."
    daily = pd.read_csv(DAILY_PATH, parse_dates=["date"])

    features_df = build_time_features(daily)

    # Model-ready subset drops initial warm-up rows (first 30 days) where lags/rolls are NaN
    model_ready = features_df.dropna().reset_index(drop=True)

    features_df.to_csv(PROCESSED_DIR / "features_daily_with_warmups.csv", index=False)
    model_ready.to_csv(OUT_PATH, index=False)

    print(f"[FEATURES] Total rows (with warmups): {len(features_df)} | Columns: {features_df.shape[1]}")
    print(f"[FEATURES] Model-ready rows (no NaN) : {len(model_ready)}")
    print(f"[FEATURES] Date range (model-ready)  : {model_ready['date'].min().date()} to {model_ready['date'].max().date()}")
    print(f"[FEATURES] Saved: {OUT_PATH}")


if __name__ == "__main__":
    main()
