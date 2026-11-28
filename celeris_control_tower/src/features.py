"""Feature engineering, macro lead/lag discovery, and intermittency classification."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import PROCESSED_DIR


MACRO_COLS = [
    "ISM_Manufacturing_PMI",
    "Auto_Production_YoY_Pct",
    "Vehicle_Inventory_Days",
    "Raw_Material_Cost_Index",
    "New_Vehicle_Orders_Index",
    "Industrial_Util_Rate_Pct",
    "Fuel_Price_Index",
    "EV_Adoption_Index",
]


def _ym_to_int(ym: pd.Series) -> pd.Series:
    y = ym.str.slice(0, 4).astype(int)
    m = ym.str.slice(5, 7).astype(int)
    return y * 12 + (m - 1)


def compute_macro_lead_lag(proc_dir: Path = PROCESSED_DIR) -> pd.DataFrame:
    """Compute cross-correlation between macro indicators (lags 0-6) and Product_Family demand,
    plus pre-2023 vs post-2023 stability check."""
    train = pd.read_pickle(proc_dir / "train_unconstrained.pkl")
    macro = pd.read_pickle(proc_dir / "clean_macro.pkl").sort_values("Date").reset_index(drop=True)

    fam_monthly = (
        train.groupby(["Date", "Product_Family"], as_index=False)["Unconstrained_Demand"]
        .sum()
        .pivot(index="Date", columns="Product_Family", values="Unconstrained_Demand")
        .sort_index()
    )
    # YoY % change to remove trend/seasonality bias when correlating with macro
    fam_yoy = fam_monthly.pct_change(12)
    macro_idx = macro.set_index("Date")[MACRO_COLS]

    rows: list[dict[str, Any]] = []
    for fam in fam_monthly.columns:
        y_full = fam_yoy[fam].dropna()
        for ind in MACRO_COLS:
            best_lag, best_corr = 0, 0.0
            lag_corrs = {}
            for lag in range(0, 7):
                x_lag = macro_idx[ind].shift(lag)
                aligned = pd.concat([y_full, x_lag], axis=1).dropna()
                c = aligned.iloc[:, 0].corr(aligned.iloc[:, 1]) if len(aligned) >= 12 else 0.0
                c = float(0.0 if pd.isna(c) else c)
                lag_corrs[lag] = c
                if abs(c) > abs(best_corr):
                    best_corr = c
                    best_lag = lag

            # Stability check: 2020-2022 vs 2023-2026
            x_best = macro_idx[ind].shift(best_lag)
            aligned_best = pd.concat([y_full, x_best], axis=1).dropna()
            pre = aligned_best.loc[aligned_best.index < "2023-01"]
            post = aligned_best.loc[aligned_best.index >= "2023-01"]
            corr_pre = float(pre.iloc[:, 0].corr(pre.iloc[:, 1])) if len(pre) >= 8 else np.nan
            corr_post = float(post.iloc[:, 0].corr(post.iloc[:, 1])) if len(post) >= 8 else np.nan
            stable = bool(
                pd.notna(corr_pre) and pd.notna(corr_post)
                and (np.sign(corr_pre) == np.sign(corr_post))
                and abs(corr_pre - corr_post) < 0.35
            )

            rows.append({
                "Product_Family": fam,
                "Indicator": ind,
                "Best_Lag_Months": best_lag,
                "Best_Corr": round(best_corr, 4),
                "Corr_Pre_2023": round(corr_pre, 4) if pd.notna(corr_pre) else np.nan,
                "Corr_Post_2023": round(corr_post, 4) if pd.notna(corr_post) else np.nan,
                "Lag_Stable": stable,
                **{f"Lag_{k}": round(lag_corrs[k], 4) for k in range(7)},
            })

    df_out = pd.DataFrame(rows)
    df_out.to_pickle(proc_dir / "macro_lead_lag.pkl")
    df_out.to_csv(proc_dir / "macro_lead_lag.csv", index=False)
    return df_out


def compute_intermittency_table(train: pd.DataFrame) -> pd.DataFrame:
    """Classify each (SKU_ID, Region) using Syntetos-Boylan ADI and CV^2."""
    def _stats(g: pd.Series) -> pd.Series:
        n_total = len(g)
        nz = g[g > 0]
        n_nz = len(nz)
        zero_rate = float((g == 0).mean())
        if n_nz == 0:
            return pd.Series({"adi": float(n_total), "cv2": 0.0, "zero_rate": 1.0, "intermittency_class": "Lumpy"})
        adi = n_total / n_nz
        mean_nz = float(nz.mean())
        std_nz = float(nz.std(ddof=0)) if n_nz > 1 else 0.0
        cv2 = (std_nz / mean_nz) ** 2 if mean_nz > 0 else 0.0

        if adi < 1.32 and cv2 < 0.49:
            cls = "Smooth"
        elif adi < 1.32 and cv2 >= 0.49:
            cls = "Erratic"
        elif adi >= 1.32 and cv2 < 0.49:
            cls = "Intermittent"
        else:
            cls = "Lumpy"
        return pd.Series({"adi": round(adi, 3), "cv2": round(cv2, 3), "zero_rate": round(zero_rate, 3), "intermittency_class": cls})

    res = train.groupby(["SKU_ID", "Region"])["Unconstrained_Demand"].apply(_stats).unstack().reset_index()
    for col in ["adi", "cv2", "zero_rate"]:
        res[col] = res[col].astype(float)
    return res


def build_event_flags(dates_df: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    """Attach event flags (price hike, pre-price hike, holiday, disruption) to (Date, SKU_ID, Region, Product_Family, Sales_Channel)."""
    out = dates_df[["Date", "Product_Family", "Region", "Sales_Channel"]].copy()
    out["is_price_change"] = 0
    out["is_pre_price_hike"] = 0
    out["is_holiday"] = 0
    out["is_disruption"] = 0

    for _, ev in events.iterrows():
        s_m = ev["Start_Month"]
        e_m = ev["End_Month"] if pd.notna(ev["End_Month"]) else "2099-12"
        in_win = (out["Date"] >= s_m) & (out["Date"] <= e_m)

        st = str(ev["Scope_Type"])
        sv = str(ev["Scope_Value"])
        if st == "Global":
            scope_mask = pd.Series(True, index=out.index)
        elif st == "Region":
            scope_mask = out["Region"] == sv
        elif st == "Product_Family":
            scope_mask = out["Product_Family"] == sv
        elif st == "Channel":
            scope_mask = out["Sales_Channel"] == sv
        else:
            scope_mask = pd.Series(True, index=out.index)

        mask = in_win & scope_mask
        et = str(ev["Event_Type"])
        if et == "Price Change":
            out.loc[mask, "is_price_change"] = 1
            pre_m = (pd.to_datetime(s_m, format="%Y-%m") - pd.DateOffset(months=1)).strftime("%Y-%m")
            out.loc[(out["Date"] == pre_m) & scope_mask, "is_pre_price_hike"] = 1
        elif et == "Holiday":
            out.loc[mask, "is_holiday"] = 1
        elif et in ("Disruption", "Supply Constraint"):
            out.loc[mask, "is_disruption"] = 1

    return out[["is_price_change", "is_pre_price_hike", "is_holiday", "is_disruption"]]


def build_origin_features(
    history_df: pd.DataFrame,
    target_df: pd.DataFrame,
    cutoff_date: str,
    sku_df: pd.DataFrame,
    macro_df: pd.DataFrame,
    events_df: pd.DataFrame,
) -> pd.DataFrame:
    """Build leak-free features for target_df anchored at cutoff_date."""
    hist = history_df[history_df["Date"] <= cutoff_date].copy()
    cutoff_int = int(cutoff_date[:4]) * 12 + int(cutoff_date[5:7]) - 1

    hist["date_int"] = _ym_to_int(hist["Date"])
    hist["months_ago"] = cutoff_int - hist["date_int"]

    # Origin-anchored series stats per (SKU_ID, Region)
    def _agg_series(df_sub: pd.DataFrame, col: str = "Unconstrained_Demand") -> pd.DataFrame:
        g = df_sub.groupby(["SKU_ID", "Region"])
        last_1 = df_sub[df_sub["months_ago"] == 0].set_index(["SKU_ID", "Region"])[col]
        last_3 = df_sub[df_sub["months_ago"] < 3].groupby(["SKU_ID", "Region"])[col].mean()
        last_6 = df_sub[df_sub["months_ago"] < 6].groupby(["SKU_ID", "Region"])[col].mean()
        last_12 = df_sub[df_sub["months_ago"] < 12].groupby(["SKU_ID", "Region"])[col].mean()
        last_12_std = df_sub[df_sub["months_ago"] < 12].groupby(["SKU_ID", "Region"])[col].std().fillna(0)
        last_24 = df_sub[df_sub["months_ago"] < 24].groupby(["SKU_ID", "Region"])[col].mean()
        zero_12 = df_sub[df_sub["months_ago"] < 12].groupby(["SKU_ID", "Region"])[col].apply(lambda s: (s == 0).mean())
        all_mean = g[col].mean()
        res = pd.DataFrame({
            "orig_last_1m": last_1,
            "orig_mean_3m": last_3,
            "orig_mean_6m": last_6,
            "orig_mean_12m": last_12,
            "orig_std_12m": last_12_std,
            "orig_mean_24m": last_24,
            "orig_zero_12m": zero_12,
            "orig_all_mean": all_mean,
        }).reset_index()
        return res

    series_stats = _agg_series(hist)

    # Seasonal profile at origin: average by (SKU_ID, Region, Month)
    seas = (
        hist[hist["months_ago"] < 36]
        .groupby(["SKU_ID", "Region", "Month"], as_index=False)["Unconstrained_Demand"]
        .mean()
        .rename(columns={"Unconstrained_Demand": "orig_same_month_mean"})
    )

    df = target_df.copy()
    df["date_int"] = _ym_to_int(df["Date"])
    df["horizon_h"] = df["date_int"] - cutoff_int

    # Merge SKU master
    sku_cols = ["SKU_ID", "Size_Class", "Powertrain_Application", "Launch_Date", "EOL_Date", "Replaces_SKU"]
    df = df.merge(sku_df[sku_cols], on="SKU_ID", how="left")

    # Merge origin stats
    df = df.merge(series_stats, on=["SKU_ID", "Region"], how="left")
    df = df.merge(seas, on=["SKU_ID", "Region", "Month"], how="left")

    # Cold-start transfer from Replaces_SKU where SKU has no history at origin
    cold_mask = df["orig_all_mean"].isna() & df["Replaces_SKU"].notna()
    if cold_mask.any():
        rep_stats = series_stats.rename(columns={"SKU_ID": "Replaces_SKU"})
        rep_seas = seas.rename(columns={"SKU_ID": "Replaces_SKU"})
        cold_df = df.loc[cold_mask, ["Replaces_SKU", "Region", "Month"]].merge(
            rep_stats, on=["Replaces_SKU", "Region"], how="left"
        ).merge(
            rep_seas, on=["Replaces_SKU", "Region", "Month"], how="left"
        )
        stat_cols = ["orig_last_1m", "orig_mean_3m", "orig_mean_6m", "orig_mean_12m", "orig_std_12m", "orig_mean_24m", "orig_zero_12m", "orig_all_mean", "orig_same_month_mean"]
        for c in stat_cols:
            df.loc[cold_mask, c] = cold_df[c].values

    # Fallback to Product_Family + Region mean if still missing
    fam_reg_mean = hist.groupby(["Product_Family", "Region"])["Unconstrained_Demand"].transform("mean")
    fam_reg_tbl = hist.assign(_m=fam_reg_mean).groupby(["Product_Family", "Region"], as_index=False)["_m"].first()
    df = df.merge(fam_reg_tbl, on=["Product_Family", "Region"], how="left")
    for c in ["orig_last_1m", "orig_mean_3m", "orig_mean_6m", "orig_mean_12m", "orig_mean_24m", "orig_all_mean", "orig_same_month_mean"]:
        df[c] = df[c].fillna(df["_m"]).fillna(0.0)
    df["orig_std_12m"] = df["orig_std_12m"].fillna(0.0)
    df["orig_zero_12m"] = df["orig_zero_12m"].fillna(0.0)
    df = df.drop(columns=["_m"])

    # Calendar & Lifecycle features
    df["Quarter"] = (df["Month"] - 1) // 3 + 1
    df["month_sin"] = np.sin(2 * np.pi * df["Month"] / 12.0)
    df["month_cos"] = np.cos(2 * np.pi * df["Month"] / 12.0)

    launch_int = np.where(df["Launch_Date"].notna(), _ym_to_int(df["Launch_Date"].fillna("2015-01")), 2015 * 12)
    eol_int = np.where(df["EOL_Date"].notna(), _ym_to_int(df["EOL_Date"].fillna("2099-12")), 2099 * 12)
    df["months_since_launch"] = np.maximum(0, df["date_int"] - launch_int)
    df["months_to_eol"] = np.clip(eol_int - df["date_int"], -12, 120)
    df["is_active_lifecycle"] = ((df["date_int"] >= launch_int) & (df["date_int"] <= eol_int)).astype(int)

    # Macro features (lag 0, 1, 2, 3)
    m_sorted = macro_df.sort_values("Date").reset_index(drop=True)
    m_feats = m_sorted[["Date"] + MACRO_COLS].copy()
    for lag in (1, 2, 3):
        for col in MACRO_COLS:
            m_feats[f"{col}_lag{lag}"] = m_feats[col].shift(lag).bfill()
    df = df.merge(m_feats, on="Date", how="left")

    # EV Shift interactions
    df["is_ev"] = (df["Powertrain_Application"] == "EV").astype(int)
    df["is_ice"] = (df["Powertrain_Application"] == "ICE").astype(int)
    df["ev_x_adoption"] = df["is_ev"] * df["EV_Adoption_Index"]
    df["ice_x_adoption"] = df["is_ice"] * df["EV_Adoption_Index"]

    # Events
    ev_flags = build_event_flags(df, events_df)
    df = pd.concat([df.reset_index(drop=True), ev_flags.reset_index(drop=True)], axis=1)

    return df


if __name__ == "__main__":
    df_ll = compute_macro_lead_lag()
    print("Macro Lead/Lag top correlations:")
    print(df_ll.sort_values("Best_Corr", key=abs, ascending=False).head(10)[
        ["Product_Family", "Indicator", "Best_Lag_Months", "Best_Corr", "Corr_Pre_2023", "Corr_Post_2023", "Lag_Stable"]
    ].to_string(index=False))
