"""Forecasting models, 19-month rolling-origin backtest, and submission generator."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

# Guard against incompatible dask + pandas versions in Anaconda when LightGBM probes dask.dataframe
if "dask.dataframe" not in sys.modules:
    sys.modules["dask.dataframe"] = None  # type: ignore[assignment]

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.config import OUTPUT_DIR, PROCESSED_DIR, TEST_END, TEST_START, TRAIN_END
from src.features import MACRO_COLS, build_origin_features, compute_intermittency_table


CAT_COLS = [
    "Product_Family",
    "Business_Unit",
    "Region",
    "Sales_Channel",
    "Customer_Name",
    "Size_Class",
    "Powertrain_Application",
    "SKU_ID",
]

NUM_COLS = [
    "Month",
    "Quarter",
    "month_sin",
    "month_cos",
    "horizon_h",
    "orig_last_1m",
    "orig_mean_3m",
    "orig_mean_6m",
    "orig_mean_12m",
    "orig_std_12m",
    "orig_mean_24m",
    "orig_zero_12m",
    "orig_all_mean",
    "orig_same_month_mean",
    "months_since_launch",
    "months_to_eol",
    "is_active_lifecycle",
    "is_ev",
    "is_ice",
    "ev_x_adoption",
    "ice_x_adoption",
    "is_price_change",
    "is_pre_price_hike",
    "is_holiday",
    "is_disruption",
] + MACRO_COLS + [f"{c}_lag{k}" for k in (1, 2, 3) for c in MACRO_COLS]


def wape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    denom = float(np.sum(np.abs(y_true)))
    return float(np.sum(np.abs(y_true - y_pred)) / denom) if denom > 0 else 0.0


def bias(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    denom = float(np.sum(np.abs(y_true)))
    return float(np.sum(y_pred - y_true) / denom) if denom > 0 else 0.0


def _sba_forecast_series(y: np.ndarray, alpha: float = 0.15) -> float:
    """Syntetos-Boylan Approximation for intermittent demand."""
    if len(y) == 0 or np.all(y == 0):
        return 0.0
    z = None
    p = None
    q = 1
    for val in y:
        if val > 0:
            z = float(val) if z is None else alpha * float(val) + (1 - alpha) * z
            p = float(q) if p is None else alpha * float(q) + (1 - alpha) * p
            q = 1
        else:
            q += 1
    if z is None or p is None or p == 0:
        return 0.0
    return (1.0 - alpha / 2.0) * (z / p)


def _baseline_predictions(
    hist: pd.DataFrame,
    target: pd.DataFrame,
    cutoff_date: str,
) -> pd.DataFrame:
    """Compute Seasonal Naive, 6M Moving Average, and SBA Intermittent predictions."""
    h_sub = hist[hist["Date"] <= cutoff_date].sort_values(["SKU_ID", "Region", "Date"])

    # 6M Moving Average
    last_6_dates = sorted(h_sub["Date"].unique())[-6:]
    ma6 = (
        h_sub[h_sub["Date"].isin(last_6_dates)]
        .groupby(["SKU_ID", "Region"], as_index=False)["Unconstrained_Demand"]
        .mean()
        .rename(columns={"Unconstrained_Demand": "pred_ma6"})
    )

    # Seasonal Naive (same Month last 12M)
    last_12_dates = sorted(h_sub["Date"].unique())[-12:]
    sn = (
        h_sub[h_sub["Date"].isin(last_12_dates)]
        .groupby(["SKU_ID", "Region", "Month"], as_index=False)["Unconstrained_Demand"]
        .mean()
        .rename(columns={"Unconstrained_Demand": "pred_seasonal_naive"})
    )

    # SBA Intermittent
    sba_tbl = (
        h_sub.groupby(["SKU_ID", "Region"])["Unconstrained_Demand"]
        .apply(lambda s: _sba_forecast_series(s.values))
        .reset_index(name="pred_sba")
    )

    out = target[["Date", "SKU_ID", "Region", "Month"]].copy()
    out = out.merge(ma6, on=["SKU_ID", "Region"], how="left")
    out = out.merge(sn, on=["SKU_ID", "Region", "Month"], how="left")
    out = out.merge(sba_tbl, on=["SKU_ID", "Region"], how="left")

    out["pred_ma6"] = out["pred_ma6"].fillna(0.0).clip(lower=0.0)
    out["pred_seasonal_naive"] = out["pred_seasonal_naive"].fillna(out["pred_ma6"]).clip(lower=0.0)
    out["pred_sba"] = out["pred_sba"].fillna(out["pred_ma6"]).clip(lower=0.0)
    return out[["pred_seasonal_naive", "pred_ma6", "pred_sba"]]


def _build_training_snapshots(
    train_df: pd.DataFrame,
    sku_df: pd.DataFrame,
    macro_df: pd.DataFrame,
    events_df: pd.DataFrame,
    max_cutoff: str,
    step_months: int = 3,
) -> pd.DataFrame:
    """Create multi-origin training dataset with 19-month horizons up to max_cutoff."""
    all_dates = sorted(train_df["Date"].unique())
    valid_cutoffs = [d for d in all_dates if "2021-01" <= d < max_cutoff]
    cutoffs = valid_cutoffs[::step_months]

    frames: list[pd.DataFrame] = []
    for c in cutoffs:
        c_dt = pd.to_datetime(c, format="%Y-%m")
        end_dt = (c_dt + pd.DateOffset(months=19)).strftime("%Y-%m")
        upper = min(end_dt, max_cutoff)
        tgt = train_df[(train_df["Date"] > c) & (train_df["Date"] <= upper)].copy()
        if len(tgt) == 0:
            continue
        feat = build_origin_features(train_df, tgt, c, sku_df, macro_df, events_df)
        frames.append(feat)

    full = pd.concat(frames, ignore_index=True)
    return full


def _prepare_lgb_matrix(df: pd.DataFrame, cat_categories: dict[str, list[str]] | None = None) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    X = df[CAT_COLS + NUM_COLS].copy()
    if cat_categories is None:
        cat_categories = {}
        for col in CAT_COLS:
            X[col] = X[col].fillna("UNKNOWN").astype(str)
            cats = sorted(X[col].unique().tolist())
            cat_categories[col] = cats
            X[col] = pd.Categorical(X[col], categories=cats)
    else:
        for col in CAT_COLS:
            X[col] = X[col].fillna("UNKNOWN").astype(str)
            X[col] = pd.Categorical(X[col], categories=cat_categories[col])
    for col in NUM_COLS:
        X[col] = pd.to_numeric(X[col], errors="coerce").fillna(0.0)
    return X, cat_categories


def _fit_quantile_lgb(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    alpha: float,
) -> lgb.LGBMRegressor:
    model = lgb.LGBMRegressor(
        objective="quantile",
        alpha=alpha,
        n_estimators=350,
        learning_rate=0.05,
        num_leaves=63,
        min_child_samples=40,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )
    model.fit(X_train, y_train)
    return model


def _fit_tweedie_lgb(X_train: pd.DataFrame, y_train: np.ndarray) -> lgb.LGBMRegressor:
    model = lgb.LGBMRegressor(
        objective="tweedie",
        tweedie_variance_power=1.3,
        n_estimators=350,
        learning_rate=0.05,
        num_leaves=63,
        min_child_samples=40,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )
    model.fit(X_train, y_train)
    return model


def run_backtest_and_forecast(
    proc_dir: Path = PROCESSED_DIR,
    out_dir: Path = OUTPUT_DIR,
) -> dict[str, Any]:
    """Run rolling-origin 19-month backtest, train final models, and generate submission."""
    out_dir.mkdir(parents=True, exist_ok=True)
    train_df = pd.read_pickle(proc_dir / "train_unconstrained.pkl")
    test_df = pd.read_pickle(proc_dir / "clean_test.pkl")
    sku_df = pd.read_pickle(proc_dir / "clean_sku_master.pkl")
    macro_df = pd.read_pickle(proc_dir / "clean_macro.pkl")
    events_df = pd.read_pickle(proc_dir / "clean_events.pkl")

    intermittency = compute_intermittency_table(train_df)
    intermittency.to_pickle(proc_dir / "intermittency.pkl")

    # 1. Rolling-Origin Backtest (two 19-month horizons: cutoff 2024-06 -> 2026-01, and 2025-03 -> 2026-10)
    bt_cutoffs = ["2024-06", "2025-03"]
    bt_preds_list: list[pd.DataFrame] = []

    for cutoff in bt_cutoffs:
        c_dt = pd.to_datetime(cutoff, format="%Y-%m")
        end_dt = (c_dt + pd.DateOffset(months=19)).strftime("%Y-%m")
        hist_sub = train_df[train_df["Date"] <= cutoff].copy()
        val_sub = train_df[(train_df["Date"] > cutoff) & (train_df["Date"] <= end_dt)].copy()

        snap_train = _build_training_snapshots(hist_sub, sku_df, macro_df, events_df, max_cutoff=cutoff, step_months=4)
        X_tr, cats = _prepare_lgb_matrix(snap_train)
        y_tr = snap_train["Unconstrained_Demand"].values

        val_feat = build_origin_features(hist_sub, val_sub, cutoff, sku_df, macro_df, events_df)
        X_va, _ = _prepare_lgb_matrix(val_feat, cats)

        m_p50 = _fit_tweedie_lgb(X_tr, y_tr)
        pred_lgb = np.clip(m_p50.predict(X_va), 0, None)
        pred_lgb = np.where(val_feat["is_active_lifecycle"].values == 1, pred_lgb, 0.0)

        baselines = _baseline_predictions(hist_sub, val_sub, cutoff)
        res = val_sub[["Date", "SKU_ID", "Region", "Product_Family", "Sales_Channel", "Unconstrained_Demand"]].copy().reset_index(drop=True)
        res["Cutoff"] = cutoff
        res["Horizon_M"] = val_feat["horizon_h"].values
        res["pred_seasonal_naive"] = baselines["pred_seasonal_naive"].values
        res["pred_ma6"] = baselines["pred_ma6"].values
        res["pred_sba"] = baselines["pred_sba"].values
        res["pred_lgb"] = pred_lgb
        bt_preds_list.append(res)

    bt_df = pd.concat(bt_preds_list, ignore_index=True)
    bt_df["Horizon_Bucket"] = pd.cut(bt_df["Horizon_M"], bins=[0, 6, 12, 19], labels=["1-6M", "7-12M", "13-19M"])

    # Compute WAPE & Bias summary
    models = ["pred_seasonal_naive", "pred_ma6", "pred_sba", "pred_lgb"]
    overall_metrics = {}
    for m in models:
        overall_metrics[m] = {
            "WAPE": round(wape(bt_df["Unconstrained_Demand"].values, bt_df[m].values), 4),
            "Bias": round(bias(bt_df["Unconstrained_Demand"].values, bt_df[m].values), 4),
        }

    # Detailed breakdown by Family, Region, Horizon_Bucket
    detail_rows = []
    for grp_col in ["Product_Family", "Region", "Horizon_Bucket"]:
        for grp_val, g in bt_df.groupby(grp_col, observed=False):
            for m in models:
                detail_rows.append({
                    "Dimension": grp_col,
                    "Segment": str(grp_val),
                    "Model": m,
                    "WAPE": round(wape(g["Unconstrained_Demand"].values, g[m].values), 4),
                    "Bias": round(bias(g["Unconstrained_Demand"].values, g[m].values), 4),
                })
    bt_metrics_df = pd.DataFrame(detail_rows)
    bt_df.to_pickle(out_dir / "backtest_predictions.pkl")
    bt_metrics_df.to_pickle(out_dir / "backtest_metrics.pkl")

    # 2. Final Training on Full History (up to 2026-10) & Predicting test.csv (2026-11 -> 2028-05)
    full_snap = _build_training_snapshots(train_df, sku_df, macro_df, events_df, max_cutoff=TRAIN_END, step_months=3)
    X_full, full_cats = _prepare_lgb_matrix(full_snap)
    y_full = full_snap["Unconstrained_Demand"].values

    test_feat = build_origin_features(train_df, test_df, TRAIN_END, sku_df, macro_df, events_df)
    X_test, _ = _prepare_lgb_matrix(test_feat, full_cats)

    model_p50 = _fit_tweedie_lgb(X_full, y_full)
    model_p10 = _fit_quantile_lgb(X_full, y_full, alpha=0.10)
    model_p90 = _fit_quantile_lgb(X_full, y_full, alpha=0.90)

    active = test_feat["is_active_lifecycle"].values == 1
    p50 = np.where(active, np.clip(model_p50.predict(X_test), 0, None), 0.0)
    p10 = np.where(active, np.clip(model_p10.predict(X_test), 0, None), 0.0)
    p90 = np.where(active, np.clip(model_p90.predict(X_test), 0, None), 0.0)

    # Enforce quantile monotonicity P10 <= P50 <= P90
    p10 = np.minimum(p10, p50)
    p90 = np.maximum(p90, p50)

    # Latest SKU price for Revenue estimation
    latest_prices = (
        train_df.sort_values("Date")
        .groupby("SKU_ID")["Unit_Price_USD"]
        .last()
    )
    est_price = test_df["SKU_ID"].map(latest_prices).fillna(train_df["Unit_Price_USD"].median())

    forecast_full = test_df.copy()
    forecast_full["P10"] = np.round(p10).astype(int)
    forecast_full["P50"] = np.round(p50).astype(int)
    forecast_full["P90"] = np.round(p90).astype(int)
    forecast_full["Unit_Price_USD"] = est_price.round(2)
    forecast_full["Revenue_P50"] = (forecast_full["P50"] * forecast_full["Unit_Price_USD"]).round(2)
    forecast_full["Revenue_P10"] = (forecast_full["P10"] * forecast_full["Unit_Price_USD"]).round(2)
    forecast_full["Revenue_P90"] = (forecast_full["P90"] * forecast_full["Unit_Price_USD"]).round(2)
    forecast_full.to_pickle(out_dir / "forecast_full.pkl")

    # Save submission.csv in exact sample_submission.csv format
    sub = forecast_full[["Date", "SKU_ID", "Region", "P50"]].rename(columns={"P50": "Units_Sold_Forecast"})
    sub.to_csv(out_dir / "submission.csv", index=False)

    # Save model feature importances for insights
    fi = pd.DataFrame({
        "Feature": X_full.columns,
        "Importance": model_p50.feature_importances_,
    }).sort_values("Importance", ascending=False)
    fi.to_csv(out_dir / "feature_importance.csv", index=False)

    summary = {
        "backtest_overall": overall_metrics,
        "submission_rows": int(len(sub)),
        "total_forecast_units_p50": int(forecast_full["P50"].sum()),
        "total_forecast_units_p90": int(forecast_full["P90"].sum()),
        "total_forecast_revenue_p50": float(round(forecast_full["Revenue_P50"].sum(), 2)),
    }
    with open(out_dir / "forecast_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return summary


if __name__ == "__main__":
    print(json.dumps(run_backtest_and_forecast(), indent=2))
