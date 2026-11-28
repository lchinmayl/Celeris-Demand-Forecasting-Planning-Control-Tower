# Celeris Automobili Industrial — Demand Forecasting & Planning Control Tower

End-to-end, reproducible demand forecasting pipeline and interactive Planning Control Tower for **Celeris Automobili Industrial** (2019-01 → 2026-10 history; 2026-11 → 2028-05 19-month unconstrained forecast).

## Architecture

```
celeris_control_tower/
├── src/
│   ├── config.py        # Paths, canonical labels, forecast horizon constants
│   ├── clean_data.py    # Rule-based cleaning, deduplication, price/currency reconciliation, dq_report.json
│   ├── anomalies.py     # Stockout reconstruction (documented + unlisted) & Anomaly Register
│   ├── features.py      # Macro lead/lag discovery, stability check, Syntetos-Boylan intermittency, ML features
│   └── forecast.py      # Baselines, SBA intermittent, Global LightGBM (P10/P50/P90), 19M rolling-origin backtest
├── app/
│   └── dashboard.py     # Streamlit Control Tower (5 required views + 5 optional views)
├── tests/
│   └── test_pipeline.py # Automated data quality & submission contract tests
├── run_pipeline.py      # One-command full execution
└── requirements.txt
```

## Quickstart (One-Command Setup)

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Place the raw CSV files (`train.csv`, `test.csv`, etc.) in `data/raw/` (or set `CELERIS_DATA_DIR=/path/to/student_data`).
3. Run the full pipeline (cleaning, anomaly engine, macro analysis, 19-month backtest, and `outputs/submission.csv`):
   ```bash
   python run_pipeline.py
   ```
4. Run automated verification tests:
   ```bash
   pytest tests/test_pipeline.py -v
   ```
5. Launch the Control Tower Dashboard locally:
   ```bash
   streamlit run app/dashboard.py
   ```

## Key Technical Decisions
- **Unconstrained Demand Reconstruction:** Replaces constrained `Units_Sold` with `Requested_Units` from `inventory_stockouts.csv` and detects unlisted stockouts on regular-ordering series (`zero_rate < 12%`) with sharp single-month drops and immediate rebounds.
- **Errors vs. Real Events:** Separates ERP errors (date formats, duplicate `Record_ID`s, sign flips, 10x/100x currency/price errors, macro decimal shifts) from real business events (stockouts, pre-price-hike early buying, customer switches, one-off spikes).
- **19-Month Direct-Horizon Global LightGBM:** Uses origin-anchored historical statistics + `horizon_h` + future macro/event/lifecycle features to prevent recursive drift over 19 months, with Tweedie (`P50`) and Quantile (`P10`, `P90`) objectives.
- **Cold-Start & Lifecycle:** Transfers historical demand profiles from `Replaces_SKU` for `Planned Launch` SKUs and enforces `0` after `EOL_Date`.

