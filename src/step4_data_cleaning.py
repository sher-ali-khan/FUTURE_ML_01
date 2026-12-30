from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

STORES_PATH = RAW_DIR / "stores.csv"
TRAIN_PATH = RAW_DIR / "train.csv"


def clean_stores(df: pd.DataFrame) -> pd.DataFrame:
    cleaned = df.copy()
    for col in ["city", "state", "type"]:
        cleaned[col] = cleaned[col].astype(str).str.strip()

    cleaned["store_nbr"] = pd.to_numeric(cleaned["store_nbr"], errors="raise").astype("int64")
    cleaned["cluster"] = pd.to_numeric(cleaned["cluster"], errors="raise").astype("int64")

    before_dups = len(cleaned)
    cleaned = cleaned.drop_duplicates().reset_index(drop=True)
    assert cleaned["store_nbr"].is_unique, "Duplicate store_nbr found in stores.csv!"

    for col in ["city", "state", "type"]:
        cleaned[col] = cleaned[col].astype("category")

    print(f"[STORES] Rows: {len(cleaned)} | Duplicates removed: {before_dups - len(cleaned)}")
    return cleaned


def clean_and_aggregate_train(train_path: Path, stores_df: pd.DataFrame) -> None:
    assert train_path.exists(), f"Missing {train_path}"

    # Read with explicit dtypes to keep 3M rows fast and memory-safe
    df = pd.read_csv(
        train_path,
        dtype={
            "id": "int64",
            "store_nbr": "int64",
            "family": "string",
            "sales": "float64",
            "onpromotion": "int64",
        },
    )

    # 1. Date conversion & chronological sort
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    invalid_dates = int(df["date"].isna().sum())
    df = df.dropna(subset=["date"]).sort_values("date")

    # 2. Exact duplicate removal
    before_rows = len(df)
    df = df.drop_duplicates().reset_index(drop=True)

    # 3. Audit invalid/negative sales & build non-negative sales_clean
    neg_sales = int((df["sales"] < 0).sum())
    zero_sales = int((df["sales"] == 0).sum())
    df["sales_clean"] = df["sales"].clip(lower=0.0)
    df["family"] = df["family"].str.strip().astype("category")

    # 4. Merge store metadata
    merged = df.merge(stores_df, on="store_nbr", how="left")
    unmatched_stores = int(merged["city"].isna().sum())

    # 5. Aggregations (daily, weekly, monthly)
    daily = (
        merged.groupby("date", as_index=False)
        .agg(
            daily_sales=("sales_clean", "sum"),
            total_promotions=("onpromotion", "sum"),
            active_records=("id", "count"),
        )
        .sort_values("date")
    )

    weekly = (
        daily.set_index("date")[["daily_sales", "total_promotions"]]
        .resample("W")
        .sum()
        .reset_index()
        .rename(columns={"daily_sales": "weekly_sales"})
    )
    month_freq = "ME" if pd.__version__ >= "2.2.0" else "M"
    monthly = (
        daily.set_index("date")[["daily_sales", "total_promotions"]]
        .resample(pd.offsets.MonthEnd(1))
        .sum()
        .reset_index()
        .rename(columns={"daily_sales": "monthly_sales"})
    )

    # Save processed outputs (CSV for portability; note parquet needs pyarrow/fastparquet)
    daily.to_csv(PROCESSED_DIR / "sales_daily.csv", index=False)
    weekly.to_csv(PROCESSED_DIR / "sales_weekly.csv", index=False)
    monthly.to_csv(PROCESSED_DIR / "sales_monthly.csv", index=False)

    # Also save category & store summaries for Step 5 EDA
    by_family = (
        merged.groupby("family", observed=False, as_index=False)["sales_clean"]
        .sum()
        .sort_values("sales_clean", ascending=False)
    )
    by_store = (
        merged.groupby(["store_nbr", "city", "state", "type", "cluster"], observed=False, as_index=False)["sales_clean"]
        .sum()
        .sort_values("sales_clean", ascending=False)
    )
    by_family.to_csv(PROCESSED_DIR / "sales_by_family.csv", index=False)
    by_store.to_csv(PROCESSED_DIR / "sales_by_store.csv", index=False)

    print(f"[TRAIN] Rows cleaned: {len(df)} | Duplicates removed: {before_rows - len(df)}")
    print(f"[TRAIN] Invalid dates: {invalid_dates} | Negative sales: {neg_sales} | Zero sales: {zero_sales}")
    print(f"[TRAIN] Unmatched store merges: {unmatched_stores}")
    print(f"[TRAIN] Daily rows: {len(daily)} | Weekly: {len(weekly)} | Monthly: {len(monthly)}")
    print(f"[TRAIN] Saved outputs to: {PROCESSED_DIR}")


if __name__ == "__main__":
    assert STORES_PATH.exists(), f"Missing {STORES_PATH}"
    cleaned_stores = clean_stores(pd.read_csv(STORES_PATH))
    cleaned_stores.to_csv(PROCESSED_DIR / "stores_cleaned.csv", index=False)
    clean_and_aggregate_train(TRAIN_PATH, cleaned_stores)
