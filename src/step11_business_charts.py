from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import seaborn as sns

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
REPORTS_DIR = PROJECT_ROOT / "outputs" / "reports"
FIG_DIR = PROJECT_ROOT / "outputs" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid")


def millions_fmt(x, _pos):
    return f"{x / 1e6:.1f}M" if abs(x) >= 1e6 else f"{x / 1e3:.0f}K"


def save_fig(filename: str) -> None:
    out = FIG_DIR / filename
    plt.tight_layout()
    plt.savefig(out, dpi=300)
    plt.close()
    print(f"[SAVED] {out}")


def main():
    daily_path = PROCESSED_DIR / "sales_daily.csv"
    monthly_path = PROCESSED_DIR / "sales_monthly.csv"
    preds_path = PROCESSED_DIR / "test_predictions.csv"
    comp_path = REPORTS_DIR / "model_comparison.csv"
    forecast_path = PROCESSED_DIR / "forecast_output.csv"

    for p in (daily_path, monthly_path, preds_path, comp_path, forecast_path):
        assert p.exists(), f"Missing required input: {p}"

    daily = pd.read_csv(daily_path, parse_dates=["date"]).sort_values("date")
    monthly = pd.read_csv(monthly_path, parse_dates=["date"]).sort_values("date")
    preds = pd.read_csv(preds_path, parse_dates=["date"]).sort_values("date")
    comp = pd.read_csv(comp_path).sort_values("RMSE", ascending=True)
    forecast = pd.read_csv(forecast_path, parse_dates=["date"]).sort_values("date")

    # 1. Actual vs Predicted Sales (Test Set: Linear Regression)
    plt.figure(figsize=(12, 5))
    plt.plot(preds["date"], preds["actual"], label="Actual Daily Sales", color="#1b4965", linewidth=1.3)
    plt.plot(
        preds["date"],
        preds["linear_regression"],
        label="Predicted (Linear Regression)",
        color="#e07a5f",
        linewidth=1.3,
        linestyle="--",
    )
    plt.title("Test Set: Actual vs. Predicted Daily Sales (Linear Regression)")
    plt.xlabel("Date")
    plt.ylabel("Sales")
    plt.gca().yaxis.set_major_formatter(mtick.FuncFormatter(millions_fmt))
    plt.legend()
    save_fig("11_actual_vs_predicted_sales.png")

    # 2. Historical Sales Trend (Daily + 30-day rolling baseline)
    daily_roll = daily["daily_sales"].rolling(30, min_periods=1).mean()
    plt.figure(figsize=(12, 5))
    plt.plot(daily["date"], daily["daily_sales"], label="Daily Sales", color="#8ecae6", linewidth=0.7)
    plt.plot(daily["date"], daily_roll, label="30-Day Rolling Average", color="#023047", linewidth=2.0)
    plt.title("Historical Sales Trend (2013–2017)")
    plt.xlabel("Date")
    plt.ylabel("Sales")
    plt.gca().yaxis.set_major_formatter(mtick.FuncFormatter(millions_fmt))
    plt.legend()
    save_fig("12_historical_sales_trend.png")

    # 3. Future Sales Forecast (Recent Actuals + 30-Day Forecast)
    hist = forecast[forecast["record_type"] == "historical_actual"]
    fut = forecast[forecast["record_type"] == "forecast_predicted"]
    plt.figure(figsize=(12, 5))
    plt.plot(hist["date"], hist["sales"], label="Historical Actual (Last 90 Days)", color="#1b4965", linewidth=1.6)
    plt.plot(
        fut["date"],
        fut["sales"],
        label="30-Day Forecast (Linear Regression)",
        color="#d62828",
        linewidth=2.0,
        marker="o",
        markersize=3.5,
    )
    if not fut.empty:
        plt.axvline(fut["date"].min(), color="#555555", linestyle=":", linewidth=1.2, label="Forecast Start")
    plt.title("30-Day Future Sales Forecast vs. Recent Actuals")
    plt.xlabel("Date")
    plt.ylabel("Sales")
    plt.gca().yaxis.set_major_formatter(mtick.FuncFormatter(millions_fmt))
    plt.legend()
    save_fig("13_future_sales_forecast.png")

    # 4. Monthly Sales Comparison (Grouped Bar by Year)
    m_df = monthly.copy()
    m_df["year"] = m_df["date"].dt.year.astype(str)
    m_df["month_num"] = m_df["date"].dt.month
    month_labels = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    m_df["month_label"] = m_df["month_num"].map(lambda m: month_labels[m - 1])

    plt.figure(figsize=(12, 5.5))
    sns.barplot(
        data=m_df,
        x="month_label",
        y="monthly_sales",
        hue="year",
        order=month_labels,
        palette="Set2",
    )
    plt.title("Monthly Sales Comparison Across Years (Note: 2017 ends Aug 15)")
    plt.xlabel("Month")
    plt.ylabel("Total Monthly Sales")
    plt.gca().yaxis.set_major_formatter(mtick.FuncFormatter(millions_fmt))
    plt.legend(title="Year")
    save_fig("14_monthly_sales_comparison.png")

    # 5. Model Performance Comparison (RMSE & WAPE side-by-side)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    sns.barplot(data=comp, y="model", x="RMSE", hue="model", palette="Blues_r", legend=False, ax=axes[0])
    axes[0].set_title("Model Error: RMSE (Lower Is Better)")
    axes[0].set_xlabel("RMSE")
    axes[0].xaxis.set_major_formatter(mtick.FuncFormatter(millions_fmt))

    sns.barplot(data=comp, y="model", x="WAPE_%", hue="model", palette="Oranges_r", legend=False, ax=axes[1])
    axes[1].set_title("Model Error: WAPE % (Lower Is Better)")
    axes[1].set_xlabel("WAPE (%)")
    save_fig("15_model_performance_comparison.png")

    # 6. Forecasted Demand Trend (Day-of-Week Pattern + 7-Day Rolling Forecast)
    fut_plot = fut.copy()
    fut_plot["dow"] = fut_plot["date"].dt.day_name()
    fut_plot["roll_7d_forecast"] = fut_plot["sales"].rolling(7, min_periods=1).mean()
    dow_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    axes[0].plot(fut_plot["date"], fut_plot["sales"], marker="o", color="#2a9d8f", label="Daily Forecast")
    axes[0].plot(fut_plot["date"], fut_plot["roll_7d_forecast"], color="#264653", linewidth=2.2, label="7-Day Avg")
    axes[0].set_title("Forecasted Demand Trajectory (Next 30 Days)")
    axes[0].set_xlabel("Date")
    axes[0].set_ylabel("Sales")
    axes[0].yaxis.set_major_formatter(mtick.FuncFormatter(millions_fmt))
    axes[0].tick_params(axis="x", rotation=25)
    axes[0].legend()

    dow_avg = fut_plot.groupby("dow", as_index=False)["sales"].mean()
    sns.barplot(data=dow_avg, x="dow", y="sales", order=dow_order, hue="dow", palette="crest", legend=False, ax=axes[1])
    axes[1].set_title("Average Forecasted Sales by Day of Week")
    axes[1].set_xlabel("Day of Week")
    axes[1].set_ylabel("Avg Forecasted Sales")
    axes[1].yaxis.set_major_formatter(mtick.FuncFormatter(millions_fmt))
    axes[1].tick_params(axis="x", rotation=25)
    save_fig("16_forecasted_demand_trend.png")


if __name__ == "__main__":
    main()
