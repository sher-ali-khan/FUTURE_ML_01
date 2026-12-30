from pathlib import Path
import pandas as pd

# 1. Resolve project paths consistently
PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
STORES_FILE = RAW_DIR / "stores.csv"
TRAIN_FILE = RAW_DIR / "train.csv"

def inspect_dataset(path: Path, label: str) -> None:
    print("=" * 70)
    print(f"{label}: {path}")
    print("=" * 70)

    if not path.exists():
        print(f"[INFO] File not found yet: {path}\n")
        return

    # Load CSV into Pandas DataFrame
    df = pd.read_csv(path)

    # First and last records
    print("\n--- First 5 records (head) ---")
    print(df.head())

    print("\n--- Last 5 records (tail) ---")
    print(df.tail())

    # Rows and columns
    rows, cols = df.shape
    print(f"\nShape: {rows} rows x {cols} columns")
    print("Columns:", list(df.columns))

    # Data types
    print("\n--- Data types (dtypes) ---")
    print(df.dtypes)

    # Missing values
    print("\n--- Missing values per column ---")
    print(df.isna().sum())

    # Duplicate records
    dup_count = df.duplicated().sum()
    print(f"\nDuplicate rows: {dup_count}")

    # Descriptive statistics (numeric + object summary)
    print("\n--- Descriptive statistics (all columns) ---")
    print(df.describe(include="all"))
    print()

if __name__ == "__main__":
    inspect_dataset(STORES_FILE, "Store Metadata (stores.csv)")
    inspect_dataset(TRAIN_FILE, "Sales Time Series (train.csv)")
