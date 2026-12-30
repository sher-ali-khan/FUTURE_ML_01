from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
FIG_DIR = PROJECT_ROOT / "outputs" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid")


def load_processed():
    daily = pd.read_csv(PROCESSED_DIR / "sales_daily.csv", parse_dates=["date"]).sort_values("date")
    weekly = pd.read_csv(PROCESSED_DIR / "sales_weekly.csv", parse_dates=["date"]).sort_values("date")
    monthly = pd.read_csv(PROCESSED_DIR / "sales_monthly.csv", parse_dates=["date"]).sort_values("date")
    by_family = pd.read_csv(PROCESSED_DIR / "sales_by_family.csv").sort_values("sales_clean", ascending=False)
    by_store = pd.read_csv(PROCESSED_DIR / "sales_by_store.csv").sort_values("sales_clean", ascending=False)
    return daily, weekly, monthly, by_family, by_store


def save_chart(filename: str) -> None:
    out_path = FIG_DIR / filename
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"[SAVED] {out_path}")


def main():
    daily, weekly, monthly, by_family, by_store = load_processed()

    # 1. Daily, weekly, and monthly sales trends (3-panel overview)
    fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=False)
    axes[0].plot(daily["date"], daily["daily_sales"], linewidth=0.8, color="#1f77b4")
    axes[0].set_title("Daily Total Sales Trend")
    axes[0].set_ylabel("Sales")

    axes[1].plot(weekly["date"], weekly["weekly_sales"], linewidth=1.5, color="#2ca02c")
    axes[1].set_title("Weekly Total Sales Trend")
    axes[1].set_ylabel("Sales")

    axes[2].plot(monthly["date"], monthly["monthly_sales"], marker="o", linewidth=2.0, color="#ff7f0e")
    axes[2].set_title("Monthly Total Sales Trend")
    axes[2].set_ylabel("Sales")
    save_chart("01_trends_daily_weekly_monthly.png")

    # 2. Monthly & yearly sales comparison (heatmap + yearly totals)
    monthly_comp = monthly.copy()
    monthly_comp["year"] = monthly_comp["date"].dt.year
    monthly_comp["month"] = monthly_comp["date"].dt.month
    pivot_m = monthly_comp.pivot(index="year", columns="month", values="monthly_sales")

    plt.figure(figsize=(11, 5))
    sns.heatmap(pivot_m, annot=False, cmap="YlGnBu", cbar_kws={"label": "Monthly Sales"})
    plt.title("Monthly vs. Yearly Sales Comparison Heatmap")
    plt.xlabel("Month")
    plt.ylabel("Year")
    save_chart("02_monthly_yearly_heatmap.png")

    yearly = monthly_comp.groupby("year", as_index=False)["monthly_sales"].sum()
    plt.figure(figsize=(8, 4.5))
    sns.barplot(data=yearly, x="year", y="monthly_sales", hue="year", palette="Blues_d", legend=False)
    plt.title("Yearly Total Sales Comparison")
    plt.ylabel("Total Sales")
    save_chart("03_yearly_sales_comparison.png")

    # 3. Top-selling products (top 15 product families)
    top_families = by_family.head(15)
    plt.figure(figsize=(10, 6))
    sns.barplot(data=top_families, y="family", x="sales_clean", hue="family", palette="viridis", legend=False)
    plt.title("Top 15 Product Families by Total Sales")
    plt.xlabel("Total Sales")
    plt.ylabel("Product Family")
    save_chart("04_top_product_families.png")

    # 4. Sales by category (all families overview)
    plt.figure(figsize=(10, 8))
    sns.barplot(data=by_family, y="family", x="sales_clean", color="#4c72b0")
    plt.title("Total Sales Across All Product Categories (Families)")
    plt.xlabel("Total Sales")
    plt.ylabel("Family")
    save_chart("05_sales_by_category.png")

    # 5. Sales by region/location proxy (city & store type)
    by_city = (
        by_store.groupby("city", as_index=False)["sales_clean"]
        .sum()
        .sort_values("sales_clean", ascending=False)
        .head(12)
    )
    plt.figure(figsize=(10, 5))
    sns.barplot(data=by_city, y="city", x="sales_clean", hue="city", palette="magma", legend=False)
    plt.title("Top 12 Cities by Total Sales (Store Location Breakdown)")
    plt.xlabel("Total Sales")
    plt.ylabel("City")
    save_chart("06_sales_by_city_top12.png")

    # 6. Seasonal patterns (day-of-week & month-of-year boxplots on daily sales)
    daily_s = daily.copy()
    daily_s["dow"] = daily_s["date"].dt.day_name()
    dow_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    plt.figure(figsize=(10, 5))
    sns.boxplot(data=daily_s, x="dow", y="daily_sales", order=dow_order)
    plt.title("Seasonal Pattern: Daily Sales by Day of Week")
    plt.xlabel("Day of Week")
    plt.ylabel("Daily Sales")
    plt.xticks(rotation=20)
    save_chart("07_seasonality_dayofweek.png")

    # 7. Sales distribution and outliers (histogram + boxplot)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    sns.histplot(daily["daily_sales"], bins=40, kde=True, ax=axes[0], color="#3b7ea1")
    axes[0].set_title("Daily Sales Distribution")
    axes[0].set_xlabel("Daily Sales")

    sns.boxplot(x=daily["daily_sales"], ax=axes[1], color="#f2a900")
    axes[1].set_title("Daily Sales Outliers (IQR Boxplot)")
    axes[1].set_xlabel("Daily Sales")
    save_chart("08_sales_distribution_outliers.png")

    # Quick console summary for business interpretation
    q1, q3 = np.percentile(daily["daily_sales"], [25, 75])
    iqr = q3 - q1
    outliers = daily[daily["daily_sales"] > q3 + 1.5 * iqr]
    print(f"[EDA] Daily sales mean={daily['daily_sales'].mean():,.2f}, median={daily['daily_sales'].median():,.2f}")
    print(f"[EDA] High-side IQR outliers: {len(outliers)} days (threshold > {q3 + 1.5 * iqr:,.2f})")
    print(f"[EDA] Top family: {by_family.iloc[0]['family']} | Top store: #{int(by_store.iloc[0]['store_nbr'])} ({by_store.iloc[0]['city']})")


if __name__ == "__main__":
    main()
