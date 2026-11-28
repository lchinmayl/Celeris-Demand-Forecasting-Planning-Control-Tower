"""Data cleaning and reconciliation pipeline for Celeris Automobili Industrial."""

from __future__ import annotations

import difflib
import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import PROCESSED_DIR, RAW_DATA_DIR


REGION_MAP = {
    "north america": "North America",
    "n. america": "North America",
    "europe": "Europe",
    "eu": "Europe",
    "asia pacific": "Asia Pacific",
    "asia-pacific": "Asia Pacific",
    "apac": "Asia Pacific",
    "india": "India",
    "latin america": "Latin America",
    "latin-america": "Latin America",
    "latam": "Latin America",
    "middle east & africa": "Middle East & Africa",
    "middle east and africa": "Middle East & Africa",
    "me&a": "Middle East & Africa",
    "mea": "Middle East & Africa",
}

CHANNEL_MAP = {
    "direct oem": "Direct OEM",
    "direct-oem": "Direct OEM",
    "oem direct": "Direct OEM",
    "tier-1 distributor": "Tier-1 Distributor",
    "tier 1 distributor": "Tier-1 Distributor",
    "t1 distributor": "Tier-1 Distributor",
    "aftermarket": "Aftermarket",
    "after-market": "Aftermarket",
    "export": "Export",
}

_SKU_RE = re.compile(r"^([A-Za-z]{3})[-_\s]?(\d{1,3})$")


def parse_year_month(series: pd.Series) -> pd.Series:
    """Parse heterogeneous date strings into canonical YYYY-MM format."""
    s = series.astype(str).str.strip()
    # Fast path for already canonical YYYY-MM
    is_canon = s.str.match(r"^\d{4}-\d{2}$")
    out = pd.Series(index=series.index, dtype="object")
    out.loc[is_canon] = s.loc[is_canon]

    rem = s.loc[~is_canon]
    if len(rem) > 0:
        # Handle YYYY/MM, YYYY-MM-DD, MMM YYYY, MMM-YYYY, MM-YYYY, MM/YYYY
        parsed = pd.to_datetime(rem, format="mixed", errors="coerce")
        # Fallback for MM-YYYY or MM/YYYY if any failed
        mask_na = parsed.isna()
        if mask_na.any():
            for fmt in ("%m-%Y", "%m/%Y", "%Y/%m", "%b %Y", "%b-%Y"):
                sub = rem.loc[mask_na]
                p2 = pd.to_datetime(sub, format=fmt, errors="coerce")
                parsed.loc[mask_na] = p2
                mask_na = parsed.isna()
                if not mask_na.any():
                    break
        out.loc[~is_canon] = parsed.dt.strftime("%Y-%m")
    return out


def standardize_sku(series: pd.Series) -> pd.Series:
    """Standardize SKU_IDs like 'BSS-66', 'CSS056', 'pmp_004' to 'AAA-NNN'."""
    def _fix(val: Any) -> Any:
        if pd.isna(val):
            return np.nan
        txt = str(val).strip().upper()
        m = _SKU_RE.match(txt)
        if m:
            return f"{m.group(1)}-{int(m.group(2)):03d}"
        return txt

    unique_vals = series.dropna().unique()
    mapping = {v: _fix(v) for v in unique_vals}
    return series.map(mapping)


def standardize_customer(series: pd.Series, canonical_customers: list[str]) -> tuple[pd.Series, int]:
    """Standardize Customer_Name using exact cleanup + fuzzy matching to canonical list."""
    canon_lower = {c.lower(): c for c in canonical_customers}
    unique_raw = series.dropna().unique()
    mapping: dict[str, str] = {}
    fixed_count = 0

    for raw in unique_raw:
        s = re.sub(r"\s+", " ", str(raw).strip())
        s_clean = re.sub(r",?\s*(Inc\.?|LLC|Ltd\.?)$", "", s, flags=re.IGNORECASE).strip()
        low = s_clean.lower()
        if low in canon_lower:
            target = canon_lower[low]
        else:
            # Remove spaces to catch 'ApexTier One' vs 'Apex Tier One'
            no_space = low.replace(" ", "")
            ns_map = {c.lower().replace(" ", ""): c for c in canonical_customers}
            if no_space in ns_map:
                target = ns_map[no_space]
            else:
                matches = difflib.get_close_matches(s_clean, canonical_customers, n=1, cutoff=0.72)
                target = matches[0] if matches else s_clean
        mapping[raw] = target
        if target != raw:
            fixed_count += int((series == raw).sum())

    return series.map(mapping), fixed_count


def clean_macro(raw_dir: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Clean macro_indicators.csv: dates, 2019 decimal/pct mismatch, PMI typo, nulls."""
    df = pd.read_csv(raw_dir / "macro_indicators.csv", low_memory=False)
    report: dict[str, Any] = {"raw_rows": int(len(df)), "issues": {}}

    df["Date"] = parse_year_month(df["Date"])
    dup_macro = int(df.duplicated(subset=["Date"]).sum())
    report["issues"]["duplicate_dates_removed"] = dup_macro
    df = df.drop_duplicates(subset=["Date"], keep="last").sort_values("Date").reset_index(drop=True)
    df["Year"] = df["Date"].str.slice(0, 4).astype(int)
    df["Month"] = df["Date"].str.slice(5, 7).astype(int)

    # Fix 2019 Auto_Production_YoY_Pct stored as decimals (e.g. -0.015 -> -1.5)
    mask_auto = (df["Year"] == 2019) & (df["Auto_Production_YoY_Pct"].abs() < 0.5)
    report["issues"]["auto_prod_decimal_to_pct_fixed"] = int(mask_auto.sum())
    df.loc[mask_auto, "Auto_Production_YoY_Pct"] = df.loc[mask_auto, "Auto_Production_YoY_Pct"] * 100.0

    # Fix ISM_Manufacturing_PMI 10x decimal-shift typo (e.g. 4.79 -> 47.9)
    mask_pmi = df["ISM_Manufacturing_PMI"] < 15.0
    report["issues"]["pmi_decimal_shift_fixed"] = int(mask_pmi.sum())
    df.loc[mask_pmi, "ISM_Manufacturing_PMI"] = df.loc[mask_pmi, "ISM_Manufacturing_PMI"] * 10.0

    # Interpolate missing indicator values linearly over time
    indicator_cols = [c for c in df.columns if c not in ("Date", "Year", "Month")]
    null_counts = df[indicator_cols].isna().sum().to_dict()
    total_nulls = int(sum(null_counts.values()))
    report["issues"]["missing_values_interpolated"] = {k: int(v) for k, v in null_counts.items() if v > 0}
    report["issues"]["total_missing_interpolated"] = total_nulls
    df[indicator_cols] = df[indicator_cols].interpolate(method="linear", limit_direction="both")

    report["clean_rows"] = int(len(df))
    return df, report


def clean_sku_master(raw_dir: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load and standardize sku_master.csv."""
    df = pd.read_csv(raw_dir / "sku_master.csv", low_memory=False)
    for col in df.select_dtypes(include=["object", "string"]).columns:
        df[col] = df[col].astype(str).str.strip().replace({"nan": np.nan, "None": np.nan, "": np.nan})
    df["SKU_ID"] = standardize_sku(df["SKU_ID"])
    df["Launch_Date"] = np.where(df["Launch_Date"].notna(), parse_year_month(df["Launch_Date"].fillna("")), np.nan)
    df["EOL_Date"] = np.where(df["EOL_Date"].notna(), parse_year_month(df["EOL_Date"].fillna("")), np.nan)
    return df, {"raw_rows": int(len(df)), "clean_rows": int(len(df)), "issues": {}}


def clean_events(raw_dir: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load and standardize events_calendar.csv."""
    df = pd.read_csv(raw_dir / "events_calendar.csv", low_memory=False)
    for col in df.select_dtypes(include=["object", "string"]).columns:
        df[col] = df[col].astype(str).str.strip().replace({"nan": np.nan, "None": np.nan, "": np.nan})
    df["Start_Date_Raw"] = df["Start_Date"]
    df["End_Date_Raw"] = df["End_Date"]
    df["Start_Month"] = parse_year_month(df["Start_Date"])
    df["End_Month"] = np.where(df["End_Date"].notna(), parse_year_month(df["End_Date"].fillna("")), np.nan)
    return df, {"raw_rows": int(len(df)), "clean_rows": int(len(df)), "issues": {}}


def clean_stockouts(raw_dir: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load and standardize inventory_stockouts.csv."""
    df = pd.read_csv(raw_dir / "inventory_stockouts.csv", low_memory=False)
    df["Date"] = parse_year_month(df["Date"])
    df["SKU_ID"] = standardize_sku(df["SKU_ID"])
    df["Region"] = df["Region"].astype(str).str.strip().str.lower().map(REGION_MAP).fillna(df["Region"].str.strip())
    return df, {"raw_rows": int(len(df)), "clean_rows": int(len(df)), "issues": {}}


def clean_train(
    raw_dir: Path,
    sku_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Clean train.csv according to all 7 business rules and return DQ report."""
    df = pd.read_csv(raw_dir / "train.csv", low_memory=False)
    issues: dict[str, int] = {}
    raw_rows = int(len(df))

    # 1. Standardize Date (Rule 1: Date is authoritative)
    non_canon_dates = int((~df["Date"].astype(str).str.match(r"^\d{4}-\d{2}$")).sum())
    df["Date"] = parse_year_month(df["Date"])
    parsed_year = df["Date"].str.slice(0, 4).astype(int)
    parsed_month = df["Date"].str.slice(5, 7).astype(int)
    ym_mismatch = int(((df["Year"] != parsed_year) | (df["Month"] != parsed_month)).sum())
    df["Year"] = parsed_year
    df["Month"] = parsed_month
    issues["non_canonical_dates_reformatted"] = non_canon_dates
    issues["year_month_disagreed_with_date"] = ym_mismatch

    # 2. Deduplicate Record_ID keeping latest Load_Timestamp (Rule 2)
    df["Load_Timestamp_dt"] = pd.to_datetime(df["Load_Timestamp"], errors="coerce")
    dup_rec_rows = int(df.duplicated("Record_ID", keep=False).sum())
    df = df.sort_values("Load_Timestamp_dt").drop_duplicates(subset=["Record_ID"], keep="last").copy()
    issues["duplicate_record_id_removed"] = raw_rows - int(len(df))
    issues["duplicate_record_id_rows_involved"] = dup_rec_rows

    # 3. Standardize SKU_ID & backfill master attributes
    raw_sku_str = df["SKU_ID"].astype(str)
    df["SKU_ID"] = standardize_sku(df["SKU_ID"])
    issues["sku_id_format_standardized"] = int((raw_sku_str != df["SKU_ID"]).sum())

    sku_lookup = sku_df.set_index("SKU_ID")[["Product_Family", "Business_Unit", "SKU_Description", "Launch_Date", "EOL_Date"]]
    missing_pf = int(df["Product_Family"].isna().sum())
    missing_desc = int(df["SKU_Description"].isna().sum())
    df["Product_Family"] = df["SKU_ID"].map(sku_lookup["Product_Family"]).fillna(df["Product_Family"])
    df["Business_Unit"] = df["SKU_ID"].map(sku_lookup["Business_Unit"]).fillna(df["Business_Unit"])
    df["SKU_Description"] = df["SKU_ID"].map(sku_lookup["SKU_Description"]).fillna(df["SKU_Description"])
    issues["product_family_backfilled"] = missing_pf
    issues["sku_description_backfilled"] = missing_desc

    # 4. Standardize Region, Sales_Channel, Customer_Name
    raw_reg = df["Region"].copy()
    reg_norm = df["Region"].astype(str).str.strip().str.lower().map(REGION_MAP)
    issues["region_labels_standardized"] = int((raw_reg.notna() & (raw_reg != reg_norm)).sum())
    df["Region"] = reg_norm

    # Infer missing Region from unique (SKU_ID, Customer_Name) or test.csv pairs if possible
    missing_reg_before = int(df["Region"].isna().sum())
    if missing_reg_before > 0:
        # Build lookup from clean rows in train + test for (SKU_ID, Customer_Name) -> Region
        # Note: Customer_Name may have typos, so standardize Customer_Name first!
        pass

    raw_ch = df["Sales_Channel"].copy()
    ch_norm = df["Sales_Channel"].astype(str).str.strip().str.lower().map(CHANNEL_MAP)
    issues["sales_channel_standardized"] = int((raw_ch.notna() & (raw_ch != ch_norm)).sum())
    df["Sales_Channel"] = ch_norm

    canonical_customers = sorted(test_df["Customer_Name"].dropna().unique().tolist())
    df["Customer_Name"], cust_fixed = standardize_customer(df["Customer_Name"], canonical_customers)
    issues["customer_names_standardized"] = cust_fixed

    # Now infer missing Region using (SKU_ID, Customer_Name) mode
    if missing_reg_before > 0:
        pair_reg = (
            df.dropna(subset=["Region"])
            .groupby(["SKU_ID", "Customer_Name"])["Region"]
            .agg(lambda x: x.mode().iloc[0] if len(x.mode()) > 0 else np.nan)
        )
        na_mask = df["Region"].isna()
        inferred = df.loc[na_mask].set_index(["SKU_ID", "Customer_Name"]).index.map(pair_reg)
        df.loc[na_mask, "Region"] = inferred.values
    issues["region_missing_imputed"] = missing_reg_before - int(df["Region"].isna().sum())
    if df["Region"].isna().any():
        dropped_reg = int(df["Region"].isna().sum())
        df = df.dropna(subset=["Region"]).copy()
        issues["region_missing_dropped"] = dropped_reg

    # 5. Clean Units_Sold, Unit_Price_USD, Revenue_USD (Rule 4)
    u_str = df["Units_Sold"].astype(str).str.strip()
    comma_units = int((u_str.str.contains(",", na=False) & df["Units_Sold"].notna()).sum())
    dash_units = int((u_str == "-").sum())
    u_num = pd.to_numeric(u_str.str.replace(",", "", regex=False).replace({"-": np.nan, "nan": np.nan}), errors="coerce")
    p_num = pd.to_numeric(df["Unit_Price_USD"], errors="coerce")
    r_num = pd.to_numeric(df["Revenue_USD"], errors="coerce")

    issues["units_comma_formatted_fixed"] = comma_units
    issues["units_dash_to_nan"] = dash_units

    # Flip negative Units_Sold (sign-flip ERP error)
    neg_mask = u_num < 0
    issues["negative_units_flipped"] = int(neg_mask.sum())
    u_num = u_num.abs()
    r_num = r_num.abs()

    # Compute canonical list price per (SKU_ID, Year) as median of positive prices
    df["_u"] = u_num
    df["_p"] = p_num
    df["_r"] = r_num

    pos_prices = df[df["_p"] > 0]
    sku_year_price = pos_prices.groupby(["SKU_ID", "Year"])["_p"].median()
    sku_overall_price = pos_prices.groupby("SKU_ID")["_p"].median()

    list_price = df.set_index(["SKU_ID", "Year"]).index.map(sku_year_price)
    list_price = pd.Series(list_price, index=df.index, dtype=float)
    list_price = list_price.fillna(df["SKU_ID"].map(sku_overall_price))

    zero_order_zero_price = (df["_u"] == 0) & (df["_p"] == 0)
    price_err_mask = (~zero_order_zero_price) & (
        df["_p"].isna() | (df["_p"] <= 0) | ((df["_p"] / list_price - 1.0).abs() > 0.35)
    )
    issues["zero_order_list_price_populated"] = int(zero_order_zero_price.sum())
    issues["unit_price_outliers_or_currency_fixed"] = int(price_err_mask.sum())
    df.loc[zero_order_zero_price | price_err_mask, "_p"] = list_price.loc[zero_order_zero_price | price_err_mask]

    # Recover missing Units_Sold from Revenue_USD / Unit_Price_USD where possible
    missing_u_mask = df["_u"].isna() & df["_r"].notna() & (df["_p"] > 0)
    recovered_u = (df.loc[missing_u_mask, "_r"] / df.loc[missing_u_mask, "_p"]).round()
    df.loc[missing_u_mask, "_u"] = recovered_u
    issues["units_recovered_from_revenue"] = int(missing_u_mask.sum())

    # Check remaining missing Units_Sold
    still_missing_u = int(df["_u"].isna().sum())
    issues["units_still_missing_dropped"] = still_missing_u
    if still_missing_u > 0:
        df = df.dropna(subset=["_u"]).copy()

    # Reconcile Revenue_USD = Units_Sold * Unit_Price_USD
    df["Units_Sold"] = df["_u"].round().astype(int)
    df["Unit_Price_USD"] = df["_p"].round(2)
    calc_rev = (df["Units_Sold"] * df["Unit_Price_USD"]).round(2)
    rev_mismatch = int((df["_r"].isna() | ((df["_r"] - calc_rev).abs() > 1.0)).sum())
    issues["revenue_reconciled"] = rev_mismatch
    df["Revenue_USD"] = calc_rev
    df = df.drop(columns=["_u", "_p", "_r"])

    # 6. Lifecycle enforcement (Rule 5: no sales before Launch_Date or after EOL_Date)
    df["Launch_Date"] = df["SKU_ID"].map(sku_lookup["Launch_Date"])
    df["EOL_Date"] = df["SKU_ID"].map(sku_lookup["EOL_Date"])
    before_launch = df["Launch_Date"].notna() & (df["Date"] < df["Launch_Date"])
    after_eol = df["EOL_Date"].notna() & (df["Date"] > df["EOL_Date"])
    lifecycle_viol = before_launch | after_eol
    issues["lifecycle_violations_removed"] = int(lifecycle_viol.sum())
    df = df.loc[~lifecycle_viol].copy()

    # 7. Ensure exactly one clean row per (Date, SKU_ID, Region)
    key_dups = int(df.duplicated(subset=["Date", "SKU_ID", "Region"], keep=False).sum())
    if key_dups > 0:
        df = df.sort_values("Load_Timestamp_dt").drop_duplicates(subset=["Date", "SKU_ID", "Region"], keep="last").copy()
    issues["date_sku_region_collisions_resolved"] = key_dups

    df = df.drop(columns=["Load_Timestamp_dt", "Launch_Date", "EOL_Date"]).sort_values(["Date", "SKU_ID", "Region"]).reset_index(drop=True)

    report = {
        "raw_rows": raw_rows,
        "clean_rows": int(len(df)),
        "issues": issues,
    }
    return df, report


def run_cleaning(raw_dir: Path = RAW_DATA_DIR, out_dir: Path = PROCESSED_DIR) -> dict[str, Any]:
    """Run full cleaning across all input files and save parquet + dq_report.json."""
    out_dir.mkdir(parents=True, exist_ok=True)
    test_df = pd.read_csv(raw_dir / "test.csv", low_memory=False)

    sku_df, sku_rep = clean_sku_master(raw_dir)
    macro_df, macro_rep = clean_macro(raw_dir)
    events_df, events_rep = clean_events(raw_dir)
    stockouts_df, stockouts_rep = clean_stockouts(raw_dir)
    train_df, train_rep = clean_train(raw_dir, sku_df, test_df)

    train_df.to_pickle(out_dir / "clean_train.pkl")
    macro_df.to_pickle(out_dir / "clean_macro.pkl")
    sku_df.to_pickle(out_dir / "clean_sku_master.pkl")
    events_df.to_pickle(out_dir / "clean_events.pkl")
    stockouts_df.to_pickle(out_dir / "clean_stockouts.pkl")
    test_df.to_pickle(out_dir / "clean_test.pkl")

    dq_report = {
        "train.csv": train_rep,
        "macro_indicators.csv": macro_rep,
        "sku_master.csv": sku_rep,
        "events_calendar.csv": events_rep,
        "inventory_stockouts.csv": stockouts_rep,
        "test.csv": {"raw_rows": int(len(test_df)), "clean_rows": int(len(test_df)), "issues": {}},
    }
    with open(out_dir / "dq_report.json", "w", encoding="utf-8") as f:
        json.dump(dq_report, f, indent=2)

    return dq_report


if __name__ == "__main__":
    rep = run_cleaning()
    print(json.dumps(rep, indent=2))
