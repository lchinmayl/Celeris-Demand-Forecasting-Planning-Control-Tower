"""Automated verification tests for the Celeris Control Tower pipeline."""

import json
import re
import pandas as pd

from src.config import OUTPUT_DIR, PROCESSED_DIR, RAW_DATA_DIR


def test_clean_train_rules():
    df = pd.read_pickle(PROCESSED_DIR / "clean_train.pkl")
    # Rule 1: Canonical YYYY-MM dates matching Year & Month
    assert df["Date"].str.match(r"^\d{4}-\d{2}$").all()
    assert (df["Year"] == df["Date"].str.slice(0, 4).astype(int)).all()
    assert (df["Month"] == df["Date"].str.slice(5, 7).astype(int)).all()
    # Rule 2 & Key uniqueness: One clean row per (Date, SKU_ID, Region)
    assert df.duplicated(subset=["Date", "SKU_ID", "Region"]).sum() == 0
    assert df.duplicated(subset=["Record_ID"]).sum() == 0
    # Rule 4: Non-negative Units_Sold and exact Revenue reconciliation
    assert (df["Units_Sold"] >= 0).all()
    diff = (df["Units_Sold"] * df["Unit_Price_USD"] - df["Revenue_USD"]).abs()
    assert (diff <= 0.05).all()


def test_clean_macro_and_dq_report():
    macro = pd.read_pickle(PROCESSED_DIR / "clean_macro.pkl")
    assert macro.isna().sum().sum() == 0
    assert (macro["ISM_Manufacturing_PMI"] > 30).all()
    assert (macro["Auto_Production_YoY_Pct"].abs().max() < 60).all()
    with open(PROCESSED_DIR / "dq_report.json", encoding="utf-8") as f:
        rep = json.load(f)
    assert "train.csv" in rep and "macro_indicators.csv" in rep


def test_unconstrained_demand():
    df = pd.read_pickle(PROCESSED_DIR / "train_unconstrained.pkl")
    assert (df["Unconstrained_Demand"] >= df["Units_Sold"]).all()


def test_submission_format():
    sub = pd.read_csv(OUTPUT_DIR / "submission.csv")
    test_raw = pd.read_csv(RAW_DATA_DIR / "test.csv")
    assert len(sub) == len(test_raw) == 58219
    assert list(sub.columns) == ["Date", "SKU_ID", "Region", "Units_Sold_Forecast"]
    assert sub.isna().sum().sum() == 0
    assert (sub["Units_Sold_Forecast"] >= 0).all()
    assert pd.api.types.is_integer_dtype(sub["Units_Sold_Forecast"])
