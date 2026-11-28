"""Anomaly detection, event attribution, and unconstrained demand reconstruction."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import PROCESSED_DIR


def _rolling_median_centered(s: pd.Series, window: int = 7) -> pd.Series:
    return s.rolling(window=window, center=True, min_periods=3).median()


def build_unconstrained_and_anomalies(proc_dir: Path = PROCESSED_DIR) -> dict[str, Any]:
    """Reconstruct unconstrained demand and produce a unified Anomaly Register."""
    train = pd.read_pickle(proc_dir / "clean_train.pkl")
    stockouts = pd.read_pickle(proc_dir / "clean_stockouts.pkl")
    events = pd.read_pickle(proc_dir / "clean_events.pkl")

    train = train.sort_values(["SKU_ID", "Region", "Date"]).reset_index(drop=True)
    train["Unconstrained_Demand"] = train["Units_Sold"].astype(float)
    train["Stockout_Flag"] = "None"

    # 1. Documented stockouts
    stock_agg = (
        stockouts.groupby(["Date", "SKU_ID", "Region"], as_index=False)
        .agg(
            Requested_Units=("Requested_Units", "sum"),
            Lost_Units=("Lost_Units", "sum"),
            Backordered_Units=("Backordered_Units", "sum"),
            Stockout_Days=("Stockout_Days", "max"),
            Reason=("Reason", "first"),
        )
    )
    train = train.merge(stock_agg, on=["Date", "SKU_ID", "Region"], how="left")
    doc_mask = train["Requested_Units"].notna()
    train.loc[doc_mask, "Unconstrained_Demand"] = np.maximum(
        train.loc[doc_mask, "Units_Sold"],
        train.loc[doc_mask, "Requested_Units"],
    )
    train.loc[doc_mask, "Stockout_Flag"] = "Documented"

    # Compute local surrounding median per (SKU_ID, Region) on non-zero, non-documented-stockout months
    train["_pos_units"] = np.where((train["Units_Sold"] > 0) & (~doc_mask), train["Units_Sold"], np.nan)
    local_med = train.groupby(["SKU_ID", "Region"])["_pos_units"].transform(
        lambda s: s.interpolate(limit_area="inside").rolling(7, center=True, min_periods=2).median()
    )
    local_med = local_med.fillna(train.groupby(["SKU_ID", "Region"])["Units_Sold"].transform("median"))
    train["_local_med"] = local_med.fillna(0.0)

    # 2. Unlisted stockout detection:
    # Only for regular-ordering series (zero_rate < 0.12) where a sudden partial/full drop (<45% local_med)
    # occurs with immediate rebound on both sides (avoids misclassifying bi-monthly/quarterly ordering cycles).
    zero_rate = train.groupby(["SKU_ID", "Region"])["Units_Sold"].transform(lambda s: (s == 0).mean())
    prev_u = train.groupby(["SKU_ID", "Region"])["Units_Sold"].shift(1)
    next_u = train.groupby(["SKU_ID", "Region"])["Units_Sold"].shift(-1)
    rebound_ok = (prev_u >= 0.70 * train["_local_med"]) & (next_u >= 0.70 * train["_local_med"])
    unlisted_mask = (
        (~doc_mask)
        & (zero_rate < 0.12)
        & (train["_local_med"] >= 30)
        & (train["Units_Sold"] > 0)
        & (train["Units_Sold"] < 0.45 * train["_local_med"])
        & rebound_ok
    )
    train.loc[unlisted_mask, "Unconstrained_Demand"] = np.round(train.loc[unlisted_mask, "_local_med"])
    train.loc[unlisted_mask, "Stockout_Flag"] = "Unlisted_Detected"

    # Build Anomaly Register records
    records: list[pd.DataFrame] = []

    # A. Documented stockouts
    if doc_mask.any():
        r_doc = train.loc[doc_mask, ["Date", "SKU_ID", "Region", "Product_Family", "Units_Sold", "Unconstrained_Demand", "Reason"]].copy()
        r_doc["Category"] = "Real_Event"
        r_doc["Anomaly_Type"] = "Documented_Stockout"
        r_doc["Reason"] = "Stockout: " + r_doc["Reason"].fillna("Supply constraint")
        r_doc["Action_Taken"] = "Reconstructed Unconstrained_Demand from Requested_Units"
        records.append(r_doc)

    # B. Unlisted stockouts
    if unlisted_mask.any():
        r_unl = train.loc[unlisted_mask, ["Date", "SKU_ID", "Region", "Product_Family", "Units_Sold", "Unconstrained_Demand"]].copy()
        r_unl["Category"] = "Real_Event"
        r_unl["Anomaly_Type"] = "Unlisted_Stockout_Suspected"
        r_unl["Reason"] = "Sharp single-month drop (<40% local median) with immediate rebound"
        r_unl["Action_Taken"] = "Imputed Unconstrained_Demand using surrounding non-stockout median"
        records.append(r_unl)

    # C. Early buying before price hikes (Nov/Dec spikes before Jan 1 price increase or Price Change events)
    price_months = set(events.loc[events["Event_Type"] == "Price Change", "Start_Month"].dropna())
    # Pre-price-hike months: 1 month before each Price Change month
    price_dt = pd.to_datetime(list(price_months), format="%Y-%m", errors="coerce")
    pre_price_months = set((price_dt - pd.DateOffset(months=1)).strftime("%Y-%m"))
    early_buy_mask = (
        train["Date"].isin(pre_price_months)
        & (train["_local_med"] >= 10)
        & (train["Unconstrained_Demand"] > 1.55 * train["_local_med"])
    )
    if early_buy_mask.any():
        r_eb = train.loc[early_buy_mask, ["Date", "SKU_ID", "Region", "Product_Family", "Units_Sold", "Unconstrained_Demand"]].copy()
        r_eb["Category"] = "Real_Event"
        r_eb["Anomaly_Type"] = "Early_Buying_Pre_Price_Hike"
        r_eb["Reason"] = "Demand spike (>1.55x median) in month preceding scheduled price increase"
        r_eb["Action_Taken"] = "Kept & modeled via pre_price_hike event feature"
        records.append(r_eb)

    # D. Customer switches
    prev_cust = train.groupby(["SKU_ID", "Region"])["Customer_Name"].shift(1)
    cust_switch_mask = prev_cust.notna() & (train["Customer_Name"] != prev_cust)
    if cust_switch_mask.any():
        r_cs = train.loc[cust_switch_mask, ["Date", "SKU_ID", "Region", "Product_Family", "Units_Sold", "Unconstrained_Demand"]].copy()
        r_cs["Category"] = "Structural_Change"
        r_cs["Anomaly_Type"] = "Customer_Switch"
        r_cs["Reason"] = "Customer changed from " + prev_cust.loc[cust_switch_mask] + " to " + train.loc[cust_switch_mask, "Customer_Name"]
        r_cs["Action_Taken"] = "Flagged account transition for planner review"
        records.append(r_cs)

    # E. Statistical outliers (MAD > 4.5 on Unconstrained_Demand not already flagged)
    med_series = train.groupby(["SKU_ID", "Region"])["Unconstrained_Demand"].transform("median")
    abs_dev = (train["Unconstrained_Demand"] - med_series).abs()
    mad_series = abs_dev.groupby([train["SKU_ID"], train["Region"]]).transform("median").replace(0, np.nan)
    mod_z = 0.6745 * abs_dev / mad_series
    already_flagged = doc_mask | unlisted_mask | early_buy_mask | cust_switch_mask
    outlier_mask = (~already_flagged) & (mod_z > 4.5) & (train["Unconstrained_Demand"] > 10)
    if outlier_mask.any():
        r_out = train.loc[outlier_mask, ["Date", "SKU_ID", "Region", "Product_Family", "Units_Sold", "Unconstrained_Demand"]].copy()
        r_out["Category"] = "Real_Event"
        r_out["Anomaly_Type"] = "Demand_Spike_Or_OneOff"
        r_out["Reason"] = "Modified Z-score > 4.5 vs series baseline (likely one-off order or macro shock)"
        r_out["Action_Taken"] = "Retained in history; flagged on Anomaly Monitor"
        records.append(r_out)

    anomaly_register = pd.concat(records, ignore_index=True) if records else pd.DataFrame()
    anomaly_register = anomaly_register.sort_values(["Date", "SKU_ID", "Region"]).reset_index(drop=True)

    # Clean up helper columns before saving
    train_out = train.drop(columns=["_pos_units", "_local_med", "Requested_Units", "Lost_Units", "Backordered_Units", "Stockout_Days", "Reason"], errors="ignore")
    train_out["Unconstrained_Demand"] = train_out["Unconstrained_Demand"].round().astype(int)

    train_out.to_pickle(proc_dir / "train_unconstrained.pkl")
    anomaly_register.to_pickle(proc_dir / "anomaly_register.pkl")
    anomaly_register.to_csv(proc_dir / "anomaly_register.csv", index=False)

    summary = {
        "total_anomalies": int(len(anomaly_register)),
        "by_type": anomaly_register["Anomaly_Type"].value_counts().to_dict() if len(anomaly_register) > 0 else {},
        "total_shipped_units": int(train_out["Units_Sold"].sum()),
        "total_unconstrained_units": int(train_out["Unconstrained_Demand"].sum()),
        "recovered_stockout_units": int((train_out["Unconstrained_Demand"] - train_out["Units_Sold"]).sum()),
    }
    return summary


if __name__ == "__main__":
    import json
    print(json.dumps(build_unconstrained_and_anomalies(), indent=2))
