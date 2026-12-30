# Sales & Demand Forecasting (End-to-End Internship Project)

An end-to-end time-series forecasting pipeline built on the **Kaggle Store Sales – Time Series Forecasting** dataset (**3,000,888** store-family rows from `train.csv` across **54** stores in `stores.csv`). This project covers data ingestion, cleaning, leakage-free feature engineering, chronological train/test splitting, multi-model benchmarking, recursive 30-day forecasting, and executive-ready visualization.

> **Executive Report:** `outputs/reports/Sales_and_Demand_Forecasting_Final_Report.docx`  
> **Visual Showcase:** See `outputs/figures/` for 8 EDA charts (`01`–`08`) and 6 executive charts (`11`–`16`).

---

## Project Highlights

| Metric | Value |
| :--- | :--- |
| **Raw Dataset Size** | `train.csv`: 3,000,888 rows × 6 cols \| `stores.csv`: 54 rows × 5 cols |
| **Date Range** | `2013-01-01` to `2017-08-15` (1,684 unique daily dates) |
| **Model-Ready Rows** | 1,654 daily rows × 25 columns (post 30-day warm-up) |
| **Chronological Split** | 1,323 train days (`2013-01-31`–`2016-09-17`) \| 331 test days (`2016-09-18`–`2017-08-15`) |
| **Best Model** | **Linear Regression** (`WAPE: 9.09%`, `RMSE: 118,043.12`, `MAE: 77,309.63`) |
| **30-Day Forecast Total** | **24,937,931.43** (`2017-08-16` to `2017-09-14`, avg **831,264.38/day**) |
| **Top Family / Store** | **GROCERY I** / **Store #44 (Quito)** |

---

## Repository Structure

```text
sales-demand-forecasting/
├── .gitignore
├── data/
│   ├── raw/                  # Untouched Kaggle CSVs (stores.csv, train.csv)
│   └── processed/            # Cleaned tables, lags, splits, predictions, forecast_output.csv
├── outputs/
│   ├── figures/              # 8 EDA charts (01–08) + 6 executive charts (11–16)
│   └── reports/              # model_comparison.csv, Sales_and_Demand_Forecasting_Final_Report.docx
├── src/
│   ├── verify_env.py
│   ├── step2_dataset_check.py
│   ├── step3_data_understanding.py
│   ├── step4_data_cleaning.py
│   ├── step5_eda.py
│   ├── step6_feature_engineering.py
│   ├── step7_train_test_split.py
│   ├── step8_build_models.py
│   ├── step9_evaluate_models.py
│   ├── step10_future_forecast.py
│   └── step11_business_charts.py
├── requirements.txt
└── README.md
```

### Git Hygiene Note
Keep `.venv/` out of version control, and check Kaggle competition/dataset terms before committing `data/raw/` CSVs. Committed outputs (`data/processed/forecast_output.csv`, `outputs/reports/model_comparison.csv`, and `outputs/figures/`) make the repository immediately verifiable for reviewers.

---

## Environment Setup (Python 3.11.3)

```bash
# 1. Create and activate virtual environment
python -m venv .venv
.venv\Scripts\activate.bat

# 2. Install dependencies
pip install -r requirements.txt

# 3. Register Jupyter kernel (optional)
python -m ipykernel install --user --name=forecast-3113 --display-name "Python 3.11.3 (Forecast Env)"

# 4. Verify environment
python src\verify_env.py
```

### Key Dependencies (`requirements.txt`)
```text
numpy==1.26.4
pandas==2.2.3
matplotlib==3.9.2
seaborn==0.13.2
scikit-learn==1.5.2
```

---

## Execution Order

Run each script sequentially from the project root with `(.venv)` active:

```bash
python src\step2_dataset_check.py
python src\step3_data_understanding.py
python src\step4_data_cleaning.py
python src\step5_eda.py
python src\step6_feature_engineering.py
python src\step7_train_test_split.py
python src\step8_build_models.py
python src\step9_evaluate_models.py
python src\step10_future_forecast.py
python src\step11_business_charts.py
```

> **Windows IDLE Note:** Always launch IDLE from the activated `.venv` prompt (`python -m idlelib.idle`) so it resolves `scikit-learn` and `pandas 2.2.3` instead of the global Python install.

---

## Model Evaluation Summary (331 Test Days)

| Model | MAE | MSE | RMSE | MAPE (%) | WAPE (%) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Linear Regression** | **77,309.63** | **13,934,177,682.06** | **118,043.12** | **34.82%** | **9.09%** |
| Random Forest | 78,859.14 | 15,340,095,586.12 | 123,855.14 | 35.88% | 9.27% |
| Decision Tree | 101,664.55 | 21,377,199,940.93 | 146,209.44 | 38.54% | 11.95% |
| Moving Avg (7-day) | 142,782.53 | 33,593,222,711.22 | 183,284.54 | 41.75% | 16.78% |
| Naive (Lag-1) | 160,121.66 | 44,636,645,905.49 | 211,273.86 | 45.83% | 18.82% |

---

## Business Takeaways & Limitations

* **Buffer Sizing:** Use **MAE (~77.3K/day)** for routine cycle stock and **RMSE (~118.0K/day)** for peak/promo safety stock.
* **Priority Allocation:** Focus service levels on **GROCERY I** and **Store #44 (Quito)**; align staffing with Saturday/Sunday demand peaks.
* **Limitations:** `statsmodels` Holt-Winters was skipped (not installed in `.venv`); future `total_promotions` were held constant at their last observed level; zero-sales rows (`939,130`, ~31.3%) inflate MAPE relative to WAPE.