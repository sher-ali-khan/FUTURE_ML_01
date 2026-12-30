from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
REPORTS_DIR = PROJECT_ROOT / "outputs" / "reports"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

PREDS_PATH = PROCESSED_DIR / "test_predictions.csv"
OUT_CSV = REPORTS_DIR / "model_comparison.csv"


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    y_t = y_true[mask]
    y_p = y_pred[mask]

    mae = mean_absolute_error(y_t, y_p)
    mse = mean_squared_error(y_t, y_p)
    rmse = float(np.sqrt(mse))

    # MAPE only where actual sales > 0 to avoid division-by-zero distortion
    pos_mask = y_t > 0
    mape = float(np.mean(np.abs((y_t[pos_mask] - y_p[pos_mask]) / y_t[pos_mask])) * 100.0) if np.any(pos_mask) else np.nan

    # WAPE: total absolute error / total actual sales
    denom = float(np.sum(np.abs(y_t)))
    wape = float(np.sum(np.abs(y_t - y_p)) / denom * 100.0) if denom > 0 else np.nan

    return {
        "n_eval": int(len(y_t)),
        "MAE": mae,
        "MSE": mse,
        "RMSE": rmse,
        "MAPE_%": mape,
        "WAPE_%": wape,
    }


def main():
    assert PREDS_PATH.exists(), f"Missing {PREDS_PATH}. Run Step 8 first."
    preds = pd.read_csv(PREDS_PATH, parse_dates=["date"])

    y_true = preds["actual"].to_numpy(dtype=float)
    model_cols = [c for c in preds.columns if c not in ("date", "actual")]

    rows = []
    for col in model_cols:
        metrics = compute_metrics(y_true, preds[col].to_numpy(dtype=float))
        rows.append({"model": col, **metrics})

    comp = pd.DataFrame(rows).sort_values("RMSE", ascending=True).reset_index(drop=True)
    comp.to_csv(OUT_CSV, index=False)

    best_model = comp.iloc[0]["model"]
    best_rmse = comp.iloc[0]["RMSE"]
    best_wape = comp.iloc[0]["WAPE_%"]

    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 140)
    print("[EVAL] Model Comparison (sorted by RMSE, lower is better):")
    print(comp.to_string(index=False, float_format=lambda x: f"{x:,.2f}"))
    print(f"\n[BEST MODEL] {best_model} (RMSE={best_rmse:,.2f}, WAPE={best_wape:.2f}%)")
    print(f"[SAVED] {OUT_CSV}")


if __name__ == "__main__":
    main()
