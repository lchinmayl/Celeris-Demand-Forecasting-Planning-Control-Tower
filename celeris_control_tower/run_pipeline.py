"""One-command end-to-end pipeline for Celeris Automobili Industrial Control Tower."""

import json
from src.anomalies import build_unconstrained_and_anomalies
from src.clean_data import run_cleaning
from src.features import compute_macro_lead_lag
from src.forecast import run_backtest_and_forecast


def main() -> None:
    print("1/4 Running data cleaning & DQ report...")
    dq = run_cleaning()
    print(f"    Clean train rows: {dq['train.csv']['clean_rows']:,}")

    print("2/4 Running anomaly detection & unconstrained demand reconstruction...")
    anom = build_unconstrained_and_anomalies()
    print(f"    Anomalies flagged: {anom['total_anomalies']:,} | Recovered stockout units: {anom['recovered_stockout_units']:,}")

    print("3/4 Computing macro lead/lag & stability analysis...")
    ll = compute_macro_lead_lag()
    print(f"    Evaluated {len(ll)} family-indicator pairs.")

    print("4/4 Running 19-month rolling-origin backtest & final quantile forecast...")
    fc = run_backtest_and_forecast()
    print("    Pipeline complete! Summary:")
    print(json.dumps(fc, indent=2))


if __name__ == "__main__":
    main()
