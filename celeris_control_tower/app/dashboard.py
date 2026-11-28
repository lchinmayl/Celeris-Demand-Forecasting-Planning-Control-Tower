"""Celeris Automobili Industrial: Demand Forecasting & Planning Control Tower."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent.parent
PROC_DIR = BASE_DIR / "data" / "processed"
OUT_DIR = BASE_DIR / "outputs"

st.set_page_config(
    page_title="Celeris Control Tower",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_data
def load_data():
    train = pd.read_pickle(PROC_DIR / "train_unconstrained.pkl")
    forecast = pd.read_pickle(OUT_DIR / "forecast_full.pkl")
    anomalies = pd.read_pickle(PROC_DIR / "anomaly_register.pkl")
    sku_master = pd.read_pickle(PROC_DIR / "clean_sku_master.pkl")
    macro = pd.read_pickle(PROC_DIR / "clean_macro.pkl")
    macro_ll = pd.read_pickle(PROC_DIR / "macro_lead_lag.pkl")
    intermittency = pd.read_pickle(PROC_DIR / "intermittency.pkl")
    bt_metrics = pd.read_pickle(OUT_DIR / "backtest_metrics.pkl")
    bt_preds = pd.read_pickle(OUT_DIR / "backtest_predictions.pkl")
    with open(PROC_DIR / "dq_report.json", encoding="utf-8") as f:
        dq_report = json.load(f)
    with open(OUT_DIR / "forecast_summary.json", encoding="utf-8") as f:
        fc_summary = json.load(f)
    return {
        "train": train,
        "forecast": forecast,
        "anomalies": anomalies,
        "sku_master": sku_master,
        "macro": macro,
        "macro_ll": macro_ll,
        "intermittency": intermittency,
        "bt_metrics": bt_metrics,
        "bt_preds": bt_preds,
        "dq_report": dq_report,
        "fc_summary": fc_summary,
    }


def apply_filters(df: pd.DataFrame, fam: list, reg: list, ch: list, cust: list, sku: list) -> pd.DataFrame:
    out = df
    if fam and "Product_Family" in out.columns:
        out = out[out["Product_Family"].isin(fam)]
    if reg and "Region" in out.columns:
        out = out[out["Region"].isin(reg)]
    if ch and "Sales_Channel" in out.columns:
        out = out[out["Sales_Channel"].isin(ch)]
    if cust and "Customer_Name" in out.columns:
        out = out[out["Customer_Name"].isin(cust)]
    if sku and "SKU_ID" in out.columns:
        out = out[out["SKU_ID"].isin(sku)]
    return out


def plot_continuous_timeline(hist_m: pd.DataFrame, fc_m: pd.DataFrame, y_hist_col: str, y_fc_col: str, title: str, y_label: str, show_band: bool = True):
    fig = go.Figure()
    if len(hist_m) > 0:
        fig.add_trace(go.Scatter(
            x=hist_m["Date"], y=hist_m[y_hist_col],
            mode="lines", name="Actual / Unconstrained History",
            line=dict(color="#1f77b4", width=2.5),
        ))
    if len(fc_m) > 0:
        if show_band and "P90" in fc_m.columns and "P10" in fc_m.columns:
            p90_col = "P90" if y_fc_col == "P50" else "Revenue_P90"
            p10_col = "P10" if y_fc_col == "P50" else "Revenue_P10"
            fig.add_trace(go.Scatter(
                x=pd.concat([fc_m["Date"], fc_m["Date"][::-1]]),
                y=pd.concat([fc_m[p90_col], fc_m[p10_col][::-1]]),
                fill="toself", fillcolor="rgba(255, 127, 14, 0.18)",
                line=dict(color="rgba(255,255,255,0)"),
                name="P10–P90 Uncertainty Band",
            ))
        # Connect last history point to first forecast point seamlessly
        if len(hist_m) > 0:
            x_fc = pd.concat([hist_m["Date"].iloc[-1:], fc_m["Date"]])
            y_fc = pd.concat([hist_m[y_hist_col].iloc[-1:], fc_m[y_fc_col]])
        else:
            x_fc, y_fc = fc_m["Date"], fc_m[y_fc_col]
        fig.add_trace(go.Scatter(
            x=x_fc, y=y_fc,
            mode="lines", name="Forecast (P50)",
            line=dict(color="#ff7f0e", width=2.5, dash="dash"),
        ))
        fig.add_vline(x="2026-10", line_width=1.5, line_dash="dot", line_color="gray")
        fig.add_vrect(x0="2026-10", x1=fc_m["Date"].max(), fillcolor="rgba(255, 127, 14, 0.06)", line_width=0)

    fig.update_layout(title=title, yaxis_title=y_label, xaxis_title="Month", hovermode="x unified", height=390, margin=dict(t=45, b=30))
    return fig


def main():
    data = load_data()
    train_raw = data["train"]
    fc_raw = data["forecast"]

    st.sidebar.title("🚗 Celeris Control Tower")
    st.sidebar.caption("Global Filters (Shared Across All Views)")

    all_fams = sorted(train_raw["Product_Family"].dropna().unique())
    all_regs = sorted(train_raw["Region"].dropna().unique())
    all_chs = sorted(train_raw["Sales_Channel"].dropna().unique())
    all_custs = sorted(train_raw["Customer_Name"].dropna().unique())

    sel_fam = st.sidebar.multiselect("Product Family", all_fams)
    sel_reg = st.sidebar.multiselect("Region", all_regs)
    sel_ch = st.sidebar.multiselect("Sales Channel", all_chs)
    sel_cust = st.sidebar.multiselect("Customer", all_custs)

    avail_skus = sorted(
        apply_filters(train_raw, sel_fam, sel_reg, sel_ch, sel_cust, [])["SKU_ID"].unique()
    )
    sel_sku = st.sidebar.multiselect("SKU_ID (optional)", avail_skus)

    train = apply_filters(train_raw, sel_fam, sel_reg, sel_ch, sel_cust, sel_sku)
    fc = apply_filters(fc_raw, sel_fam, sel_reg, sel_ch, sel_cust, sel_sku)
    anoms = apply_filters(data["anomalies"], sel_fam, sel_reg, [], [], sel_sku)

    st.title("Celeris Automobili Industrial — Demand & Planning Control Tower")

    tabs = st.tabs([
        "1. Executive Overview",
        "2. Data Health",
        "3. Demand Explorer",
        "4. Anomaly Monitor",
        "5. Forecast & Accuracy",
        "6. Macro Lead/Lag",
        "7. What-If Simulator",
        "8. P90 Procurement Plan",
        "9. Planner Exceptions",
        "10. Data Download",
    ])

    # 1. EXECUTIVE OVERVIEW
    with tabs[0]:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("19M Forecast Units (P50)", f"{fc['P50'].sum():,}")
        c2.metric("19M Forecast Units (P90)", f"{fc['P90'].sum():,}")
        c3.metric("19M Forecast Revenue (P50)", f"${fc['Revenue_P50'].sum()/1e6:,.2f}M")
        recovered = int((train["Unconstrained_Demand"] - train["Units_Sold"]).sum())
        c4.metric("Historical Stockout Units Recovered", f"{recovered:,}")

        hist_m = train.groupby("Date", as_index=False)[["Units_Sold", "Unconstrained_Demand", "Revenue_USD"]].sum().sort_values("Date")
        fc_m = fc.groupby("Date", as_index=False)[["P10", "P50", "P90", "Revenue_P10", "Revenue_P50", "Revenue_P90"]].sum().sort_values("Date")

        st.plotly_chart(plot_continuous_timeline(hist_m, fc_m, "Unconstrained_Demand", "P50", "Continuous Units Trend: Unconstrained History → 19-Month Forecast", "Units"), use_container_width=True)
        st.plotly_chart(plot_continuous_timeline(hist_m, fc_m, "Revenue_USD", "Revenue_P50", "Continuous Revenue Trend: History → 19-Month Forecast (USD)", "Revenue (USD)"), use_container_width=True)

        col_a, col_b, col_c = st.columns(3)
        with col_a:
            fig_f = px.pie(fc.groupby("Product_Family", as_index=False)["P50"].sum(), names="Product_Family", values="P50", title="Forecast Mix by Family")
            st.plotly_chart(fig_f, use_container_width=True)
        with col_b:
            fig_r = px.pie(fc.groupby("Region", as_index=False)["P50"].sum(), names="Region", values="P50", title="Forecast Mix by Region")
            st.plotly_chart(fig_r, use_container_width=True)
        with col_c:
            fig_c = px.pie(fc.groupby("Sales_Channel", as_index=False)["P50"].sum(), names="Sales_Channel", values="P50", title="Forecast Mix by Channel")
            st.plotly_chart(fig_c, use_container_width=True)

    # 2. DATA HEALTH
    with tabs[1]:
        st.subheader("Pipeline Data Quality Report (Before vs. After Cleaning)")
        dq = data["dq_report"]
        file_rows = []
        issue_rows = []
        for fname, info in dq.items():
            file_rows.append({"File": fname, "Raw Rows": info["raw_rows"], "Clean Rows": info["clean_rows"], "Rows Removed": info["raw_rows"] - info["clean_rows"]})
            for k, v in info.get("issues", {}).items():
                if isinstance(v, dict):
                    continue
                issue_rows.append({"File": fname, "Issue Type": k, "Records Fixed / Flagged": v})

        st.dataframe(pd.DataFrame(file_rows), use_container_width=True, hide_index=True)
        df_iss = pd.DataFrame(issue_rows).sort_values("Records Fixed / Flagged", ascending=False)
        fig_dq = px.bar(df_iss, x="Records Fixed / Flagged", y="Issue Type", color="File", orientation="h", title="Data Quality Issues Fixed by Type & File")
        fig_dq.update_layout(height=520)
        st.plotly_chart(fig_dq, use_container_width=True)

    # 3. DEMAND EXPLORER
    with tabs[2]:
        st.subheader("Demand Explorer: Seasonality, Intermittency & Lifecycle")
        col1, col2 = st.columns(2)
        with col1:
            seas = train.groupby("Month", as_index=False)["Unconstrained_Demand"].mean()
            fig_s = px.bar(seas, x="Month", y="Unconstrained_Demand", title="Average Monthly Seasonality (Unconstrained Demand)")
            st.plotly_chart(fig_s, use_container_width=True)
        with col2:
            inter = data["intermittency"]
            inter_f = inter[inter["SKU_ID"].isin(train["SKU_ID"].unique()) & inter["Region"].isin(train["Region"].unique())]
            cls_cnt = inter_f["intermittency_class"].value_counts().reset_index()
            cls_cnt.columns = ["Class", "Series Count"]
            fig_i = px.bar(cls_cnt, x="Class", y="Series Count", color="Class", title="Syntetos-Boylan Intermittency Classification")
            st.plotly_chart(fig_i, use_container_width=True)

        drill = (
            train.groupby(["Product_Family", "SKU_ID", "Region", "Customer_Name"], as_index=False)
            .agg(Total_Units=("Unconstrained_Demand", "sum"), Zero_Months=("Units_Sold", lambda s: int((s == 0).sum())), Months=("Date", "count"))
            .sort_values("Total_Units", ascending=False)
            .head(200)
        )
        st.dataframe(drill, use_container_width=True, hide_index=True)

    # 4. ANOMALY MONITOR
    with tabs[3]:
        st.subheader("Anomaly Monitor: Errors vs. Real Events & Stockout Reconstruction")
        anom_types = sorted(anoms["Anomaly_Type"].unique()) if len(anoms) > 0 else []
        sel_atype = st.multiselect("Filter Anomaly Type", anom_types, default=anom_types)
        anoms_f = anoms[anoms["Anomaly_Type"].isin(sel_atype)] if len(anoms) > 0 else anoms

        ts_a = train.groupby("Date", as_index=False)[["Units_Sold", "Unconstrained_Demand"]].sum().sort_values("Date")
        fig_a = go.Figure()
        fig_a.add_trace(go.Scatter(x=ts_a["Date"], y=ts_a["Units_Sold"], name="Shipped (Units_Sold)", line=dict(color="#636efa", width=2)))
        fig_a.add_trace(go.Scatter(x=ts_a["Date"], y=ts_a["Unconstrained_Demand"], name="Unconstrained Demand", line=dict(color="#00cc96", width=2, dash="dot")))
        if len(anoms_f) > 0:
            anom_pts = anoms_f.groupby(["Date", "Anomaly_Type"], as_index=False)["Unconstrained_Demand"].sum()
            anom_pts = anom_pts.merge(ts_a[["Date", "Unconstrained_Demand"]], on="Date", suffixes=("_anom", "_tot"))
            for atype, g in anom_pts.groupby("Anomaly_Type"):
                fig_a.add_trace(go.Scatter(x=g["Date"], y=g["Unconstrained_Demand_tot"], mode="markers", name=f"Flag: {atype}", marker=dict(size=9)))
        fig_a.update_layout(title="Shipped vs. Unconstrained Demand with Flagged Anomalies", height=400)
        st.plotly_chart(fig_a, use_container_width=True)
        st.dataframe(anoms_f.head(300), use_container_width=True, hide_index=True)

    # 5. FORECAST & ACCURACY
    with tabs[4]:
        st.subheader("19-Month Rolling-Origin Backtest Accuracy (WAPE & Bias)")
        ov = data["fc_summary"]["backtest_overall"]
        ov_df = pd.DataFrame([{"Model": k, "WAPE": v["WAPE"], "Bias": v["Bias"]} for k, v in ov.items()])
        c_l, c_r = st.columns([1, 2])
        with c_l:
            st.dataframe(ov_df, use_container_width=True, hide_index=True)
        with c_r:
            btm = data["bt_metrics"]
            dim = st.selectbox("Breakdown Dimension", ["Product_Family", "Region", "Horizon_Bucket"])
            sub_btm = btm[(btm["Dimension"] == dim) & (btm["Model"] == "pred_lgb")]
            fig_bt = px.bar(sub_btm, x="Segment", y="WAPE", color="Segment", title=f"Global LightGBM Backtest WAPE by {dim}")
            st.plotly_chart(fig_bt, use_container_width=True)

        bt_p = data["bt_preds"]
        bt_p = apply_filters(bt_p, sel_fam, sel_reg, sel_ch, [], sel_sku)
        bt_ts = bt_p.groupby("Date", as_index=False)[["Unconstrained_Demand", "pred_lgb", "pred_seasonal_naive"]].sum().sort_values("Date")
        fig_bt_ts = px.line(bt_ts, x="Date", y=["Unconstrained_Demand", "pred_lgb", "pred_seasonal_naive"], title="Backtest Validation: Actual vs. LightGBM vs. Seasonal Naive")
        st.plotly_chart(fig_bt_ts, use_container_width=True)

    # 6. MACRO LEAD/LAG HEATMAP (Optional)
    with tabs[5]:
        st.subheader("Macroeconomic Lead/Lag Discovery & Stability Over Time")
        ll = data["macro_ll"]
        piv = ll.pivot(index="Product_Family", columns="Indicator", values="Best_Corr")
        fig_hm = go.Figure(
            data=go.Heatmap(
                z=piv.values,
                x=piv.columns.tolist(),
                y=piv.index.tolist(),
                colorscale="RdBu_r",
                zmin=-1,
                zmax=1,
                text=np.round(piv.values, 2),
                texttemplate="%{text:.2f}",
                hoverongaps=False,
            )
        )
        fig_hm.update_layout(
            title="Peak Cross-Correlation (Product Family × Macro Indicator)",
            height=420,
        )
        st.plotly_chart(fig_hm, use_container_width=True)
        st.dataframe(ll[["Product_Family", "Indicator", "Best_Lag_Months", "Best_Corr", "Corr_Pre_2023", "Corr_Post_2023", "Lag_Stable"]], use_container_width=True, hide_index=True)

    # 7. WHAT-IF SIMULATOR (Optional)
    with tabs[6]:
        st.subheader("Interactive Macro What-If Simulator")
        st.caption("Simulate macroeconomic shocks on the 19-month forecast using estimated family sensitivities.")
        col_s1, col_s2, col_s3 = st.columns(3)
        pmi_delta = col_s1.slider("ISM Manufacturing PMI Shock (pts)", -8.0, 8.0, 0.0, 0.5)
        ev_delta = col_s2.slider("EV Adoption Index Shock (pts)", -15.0, 15.0, 0.0, 1.0)
        fuel_delta = col_s3.slider("Fuel Price Index Shock (%)", -25.0, 25.0, 0.0, 2.5)

        sim_fc = fc.copy()
        # Apply directional macro sensitivity: PMI ~ +1.8% per pt, EV ~ +0.4% per pt for EV / -0.3% for ICE, Fuel ~ -0.15% per %
        sku_pt = data["sku_master"].set_index("SKU_ID")["Powertrain_Application"]
        pt_series = sim_fc["SKU_ID"].map(sku_pt).fillna("Universal")
        ev_mult = np.where(pt_series == "EV", 1 + 0.004 * ev_delta, np.where(pt_series == "ICE", 1 - 0.003 * ev_delta, 1.0))
        total_mult = np.clip((1 + 0.018 * pmi_delta) * ev_mult * (1 - 0.0015 * fuel_delta), 0.3, 2.0)
        sim_fc["Sim_P50"] = np.round(sim_fc["P50"] * total_mult).astype(int)

        base_sum = int(fc["P50"].sum())
        sim_sum = int(sim_fc["Sim_P50"].sum())
        st.metric("Simulated 19M Units (vs. Baseline P50)", f"{sim_sum:,}", delta=f"{sim_sum - base_sum:+,} units ({(sim_sum - base_sum)/max(base_sum,1)*100:+.1f}%)")
        sim_m = sim_fc.groupby("Date", as_index=False)[["P50", "Sim_P50"]].sum().sort_values("Date")
        fig_sim = px.line(sim_m, x="Date", y=["P50", "Sim_P50"], title="Baseline P50 vs. Simulated Scenario")
        st.plotly_chart(fig_sim, use_container_width=True)

    # 8. P90 PROCUREMENT PLAN (Optional)
    with tabs[7]:
        st.subheader("Procurement & Safety Stock Plan (P90 vs. P50)")
        proc_df = fc.groupby(["Product_Family", "SKU_ID", "Region"], as_index=False)[["P50", "P90", "Revenue_P50", "Revenue_P90"]].sum()
        proc_df["Safety_Buffer_Units"] = proc_df["P90"] - proc_df["P50"]
        proc_df = proc_df.sort_values("Safety_Buffer_Units", ascending=False)
        st.dataframe(proc_df.head(200), use_container_width=True, hide_index=True)

    # 9. PLANNER EXCEPTIONS (Optional)
    with tabs[8]:
        st.subheader("Planner Exception List: High Uncertainty, EOL & Planned Launches")
        exc = fc.groupby(["SKU_ID", "Product_Family", "Region"], as_index=False)[["P10", "P50", "P90"]].sum()
        exc["Spread_Ratio"] = np.where(exc["P50"] > 0, (exc["P90"] - exc["P10"]) / exc["P50"], 0.0)
        sku_meta = data["sku_master"][["SKU_ID", "Lifecycle_Status", "Launch_Date", "EOL_Date", "Replaces_SKU"]]
        exc = exc.merge(sku_meta, on="SKU_ID", how="left")
        st.markdown("**Top High-Uncertainty Series (Largest P90–P10 Spread)**")
        st.dataframe(exc.sort_values("Spread_Ratio", ascending=False).head(30), use_container_width=True, hide_index=True)
        st.markdown("**Lifecycle Transitions (EOL Announced & Planned Launches)**")
        st.dataframe(sku_meta[sku_meta["Lifecycle_Status"].isin(["EOL Announced", "Planned Launch"])], use_container_width=True, hide_index=True)

    # 10. DATA DOWNLOAD (Optional)
    with tabs[9]:
        st.subheader("Export Pipeline Outputs")
        sub_csv = (OUT_DIR / "submission.csv").read_bytes()
        st.download_button("Download submission.csv (58,219 rows)", data=sub_csv, file_name="submission.csv", mime="text/csv")
        st.download_button("Download Filtered Forecast (CSV)", data=fc.to_csv(index=False).encode("utf-8"), file_name="filtered_forecast.csv", mime="text/csv")
        st.download_button("Download Anomaly Register (CSV)", data=anoms.to_csv(index=False).encode("utf-8"), file_name="anomaly_register.csv", mime="text/csv")


if __name__ == "__main__":
    main()
