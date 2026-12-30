from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
INPUT_PATH = PROCESSED_DIR / "features_daily.csv"
TRAIN_OUT = PROCESSED_DIR / "train_daily.csv"
TEST_OUT = PROCESSED_DIR / "test_daily.csv"

TEST_RATIO = 0.20  # Last 20% of dates held out for chronological evaluation


def chronological_split(df: pd.DataFrame, test_ratio: float = 0.20):
    ordered = df.sort_values("date").reset_index(drop=True).copy()
    ordered["date"] = pd.to_datetime(ordered["date"])

    # Guard against duplicate timestamps in aggregated daily series
    assert ordered["date"].is_unique, "Duplicate dates found in features_daily.csv!"

    n_total = len(ordered)
    split_idx = int(n_total * (1.0 - test_ratio))
    assert 0 < split_idx < n_total, "Invalid split index."

    train_df = ordered.iloc[:split_idx].copy()
    test_df = ordered.iloc[split_idx:].copy()

    # Strict anti-leakage boundary check
    assert train_df["date"].max() < test_df["date"].min(), "Overlap/leakage between train and test!"

    return train_df, test_df


def main():
    assert INPUT_PATH.exists(), f"Missing {INPUT_PATH}. Run Step 6 first."
    df = pd.read_csv(INPUT_PATH, parse_dates=["date"])

    train_df, test_df = chronological_split(df, test_ratio=TEST_RATIO)
    train_df.to_csv(TRAIN_OUT, index=False)
    test_df.to_csv(TEST_OUT, index=False)

    print(f"[SPLIT] Total rows : {len(df)}")
    print(
        f"[SPLIT] Train rows : {len(train_df)} "
        f"({train_df['date'].min().date()} to {train_df['date'].max().date()})"
    )
    print(
        f"[SPLIT] Test rows  : {len(test_df)} "
        f"({test_df['date'].min().date()} to {test_df['date'].max().date()})"
    )
    print(f"[SPLIT] Saved: {TRAIN_OUT} and {TEST_OUT}")


if __name__ == "__main__":
    main()
