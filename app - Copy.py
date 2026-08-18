"""
AI-Driven Defence Budget Forecasting & Allocation Analytics
Streamlit application – Forecasting (ARIMA / Prophet / XGBoost + SHAP) + RAG Chatbot + Dashboard
"""

import os
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

# Local imports
from src.forecasting import (
    ARIMAForecaster,
    ProphetForecaster,
    XGBoostForecaster,
    explain_xgboost,
)
from src.rag import build_vectorstore, load_vectorstore, DefenceBudgetRAG

# -----------------------------------------------------------------------------
# Page config & styling
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Defence Budget Intelligence",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .main-title {font-size: 2.3rem; font-weight: 700; color: #0B3D5C; margin-bottom: 0.2rem;}
    .sub-title {font-size: 1.05rem; color: #5A6A7A; margin-bottom: 1.5rem;}
    .metric-card {
        background: linear-gradient(135deg, #0B3D5C 0%, #1A5F7A 100%);
        color: white; padding: 1rem 1.2rem; border-radius: 10px; text-align: center;
    }
    .stTabs [data-baseweb="tab-list"] {gap: 8px;}
    .stTabs [data-baseweb="tab"] {
        background-color: #F0F4F8; border-radius: 8px; padding: 8px 16px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# -----------------------------------------------------------------------------
# Data loading helpers
# -----------------------------------------------------------------------------
@st.cache_data
def load_historical():
    path = Path("data/defence_budget_historical.csv")
    return pd.read_csv(path)


@st.cache_data
def load_analyst():
    return pd.read_csv("data/analyst_projections.csv")


@st.cache_data
def load_macro_future():
    return pd.read_csv("data/macro_future.csv")


@st.cache_data
def load_powerbi_data():
    return pd.read_csv("powerbi/budget_for_powerbi.csv")


@st.cache_resource
def get_vectorstore():
    vs = load_vectorstore("faiss_index")
    if vs is None:
        with st.spinner("Building FAISS index from budget documents (first run only)..."):
            vs = build_vectorstore("data/documents", "faiss_index")
    return vs


# -----------------------------------------------------------------------------
# Sidebar
# -----------------------------------------------------------------------------
with st.sidebar:
    st.image("https://img.icons8.com/color/96/shield.png", width=64)
    st.title("Defence Budget AI")
    st.caption("Self Project • Jul'26 – Present")
    st.markdown("---")
    st.markdown(
        """
        **Modules**
        - 📈 Multi-model Forecasting
        - 🧠 SHAP Explainability
        - 💬 RAG Chatbot (LangChain + FAISS)
        - 📊 Benchmark Dashboard
        """
    )
    st.markdown("---")
    st.markdown("**Macro Drivers**")
    st.markdown("• GDP Growth (%)\n• USD-INR Exchange Rate")
    st.markdown("---")
    st.caption("Data sources: Historical budgets, GlobalData & Janes style projections (demo)")


# -----------------------------------------------------------------------------
# Header
# -----------------------------------------------------------------------------
st.markdown('<p class="main-title">🛡️ AI-Driven Defence Budget Forecasting & Allocation Analytics</p>', unsafe_allow_html=True)
st.markdown(
    '<p class="sub-title">ARIMA • Prophet • XGBoost + SHAP • RAG Chatbot (LangChain + FAISS) • Power BI-ready Dashboard</p>',
    unsafe_allow_html=True,
)

# -----------------------------------------------------------------------------
# Tabs
# -----------------------------------------------------------------------------
tab1, tab2, tab3, tab4 = st.tabs([
    "📈 Forecasting Lab",
    "🧠 SHAP Explainability",
    "💬 RAG Chatbot",
    "📊 Benchmark Dashboard",
])

# =============================================================================
# TAB 1 – Forecasting Lab
# =============================================================================
with tab1:
    st.subheader("Multi-Model Defence Budget Forecast")
    st.markdown("Compare **ARIMA**, **Prophet** (with macro regressors) and **XGBoost** (lag + macro features).")

    hist = load_historical()
    analyst = load_analyst()
    macro_fut = load_macro_future()

    col_a, col_b, col_c = st.columns(3)
    with col_a:
        horizon = st.slider("Forecast horizon (years)", 3, 7, 5)
    with col_b:
        arima_order = st.selectbox("ARIMA order (p,d,q)", ["(1,1,1)", "(2,1,1)", "(1,1,2)", "(2,1,2)"], index=0)
    with col_c:
        run_btn = st.button("🚀 Run All Models", type="primary", use_container_width=True)

    if run_btn or "forecasts_ready" in st.session_state:
        with st.spinner("Training models and generating forecasts..."):
            # ----- ARIMA -----
            order = tuple(map(int, arima_order.strip("()").split(",")))
            arima = ARIMAForecaster(order=order)
            arima.fit(hist["Defence_Budget_INR_Crore"], hist["Year"])
            arima_fc = arima.forecast(steps=horizon)

            # ----- Prophet -----
            prophet = ProphetForecaster()
            prophet.fit(
                hist,
                regressors=["GDP_Growth_Pct", "USD_INR"],
            )
            prophet_fc = prophet.forecast(steps=horizon, future_regressors=macro_fut)

            # ----- XGBoost -----
            xgb_model = XGBoostForecaster()
            xgb_model, metrics = xgb_model.fit(hist)
            xgb_fc = xgb_model.forecast(steps=horizon, future_macro=macro_fut)

            # Merge
            combined = arima_fc.merge(prophet_fc, on="Year", how="outer")
            combined = combined.merge(xgb_fc, on="Year", how="outer")
            combined = combined.merge(
                analyst[["Year", "GlobalData_Projection_INR_Crore", "Janes_Projection_INR_Crore", "Consensus_Projection_INR_Crore"]],
                on="Year",
                how="left",
            )

            st.session_state["forecasts_ready"] = True
            st.session_state["combined_fc"] = combined
            st.session_state["xgb_model"] = xgb_model
            st.session_state["xgb_metrics"] = metrics
            st.session_state["hist"] = hist

        # Metrics
        m1, m2, m3 = st.columns(3)
        m1.metric("XGBoost Validation MAPE", f"{st.session_state['xgb_metrics']['MAPE']:.1f}%")
        m2.metric("XGBoost Validation RMSE", f"{st.session_state['xgb_metrics']['RMSE']:,.0f} Cr")
        m3.metric("Last Actual (2025)", f"₹{hist['Defence_Budget_INR_Crore'].iloc[-1]:,.0f} Cr")

        # Chart
        fig = go.Figure()

        # Historical
        fig.add_trace(go.Scatter(
            x=hist["Year"], y=hist["Defence_Budget_INR_Crore"],
            name="Actual", mode="lines+markers",
            line=dict(color="#0B3D5C", width=3),
        ))

        fc = st.session_state["combined_fc"]
        fig.add_trace(go.Scatter(x=fc["Year"], y=fc["ARIMA_Forecast"], name="ARIMA", line=dict(dash="dash")))
        fig.add_trace(go.Scatter(x=fc["Year"], y=fc["Prophet_Forecast"], name="Prophet", line=dict(dash="dot")))
        fig.add_trace(go.Scatter(x=fc["Year"], y=fc["XGBoost_Forecast"], name="XGBoost", line=dict(width=3, color="#E67E22")))

        # Analyst bands
        if "Consensus_Projection_INR_Crore" in fc.columns:
            fig.add_trace(go.Scatter(
                x=fc["Year"], y=fc["Consensus_Projection_INR_Crore"],
                name="Analyst Consensus", mode="markers",
                marker=dict(symbol="diamond", size=10, color="#27AE60"),
            ))

        fig.update_layout(
            title="Defence Budget: Actual vs Model Forecasts vs Analyst Projections",
            xaxis_title="Year",
            yaxis_title="Budget (₹ Crore)",
            hovermode="x unified",
            legend=dict(orientation="h", yanchor="bottom", y=1.02),
            height=520,
            template="plotly_white",
        )
        st.plotly_chart(fig, use_container_width=True)

        # Table
        st.subheader("Forecast Table")
        display_cols = ["Year", "ARIMA_Forecast", "Prophet_Forecast", "XGBoost_Forecast",
                        "GlobalData_Projection_INR_Crore", "Janes_Projection_INR_Crore", "Consensus_Projection_INR_Crore"]
        st.dataframe(
            fc[[c for c in display_cols if c in fc.columns]].style.format({
                c: "{:,.0f}" for c in display_cols if c != "Year"
            }),
            use_container_width=True,
        )

        # Download
        csv = fc.to_csv(index=False).encode("utf-8")
        st.download_button("📥 Download Forecasts (CSV)", csv, "defence_budget_forecasts.csv", "text/csv")

# =============================================================================
# TAB 2 – SHAP Explainability
# =============================================================================
with tab2:
    st.subheader("SHAP Explainability – What drives the XGBoost forecast?")
    st.markdown(
        "TreeSHAP values show the contribution of each feature "
        "(lagged budget, GDP growth, USD-INR, etc.) to the model’s predictions."
    )

    if "xgb_model" not in st.session_state:
        st.info("➡️ Please run the models in the **Forecasting Lab** tab first.")
    else:
        xgb_model = st.session_state["xgb_model"]
        hist = st.session_state["hist"]

        # Rebuild features for SHAP
        featured = xgb_model._create_features(hist).dropna()
        X = featured[xgb_model.feature_cols]

        with st.spinner("Computing SHAP values..."):
            shap_result = explain_xgboost(xgb_model.model, X)

        # Global importance bar
        imp = shap_result["global_importance"]
        fig_imp = px.bar(
            imp,
            x="Mean_Abs_SHAP",
            y="Feature",
            orientation="h",
            title="Global Feature Importance (Mean |SHAP|)",
            color="Mean_Abs_SHAP",
            color_continuous_scale="Teal",
        )
        fig_imp.update_layout(yaxis={"categoryorder": "total ascending"}, height=400)
        st.plotly_chart(fig_imp, use_container_width=True)

        st.markdown("#### Feature Importance Table")
        st.dataframe(imp.style.format({"Mean_Abs_SHAP": "{:.4f}"}), use_container_width=True)

        st.markdown(
            """
            **Interpretation notes**
            - Higher Mean |SHAP| → stronger average impact on the predicted budget.
            - Lag features usually dominate (strong auto-regressive behaviour of defence budgets).
            - Macro drivers (GDP growth, USD-INR) capture the economic environment’s influence on fiscal space.
            """
        )

# =============================================================================
# TAB 3 – RAG Chatbot
# =============================================================================
with tab3:
    st.subheader("💬 Defence Budget RAG Chatbot")
    st.markdown(
        "Ask questions about budget speeches, parliamentary reports and modernisation priorities. "
        "Powered by **LangChain + FAISS** retrieval and a local LLaMA-family LLM for generation & summarization."
    )

    # Build / load vectorstore once
    try:
        vs = get_vectorstore()
        rag = DefenceBudgetRAG(vs)
    except Exception as e:
        st.error(f"Could not initialise RAG system: {e}")
        st.stop()

    # Example questions
    examples = [
        "What was the defence allocation highlighted in the 2024 budget speech?",
        "What are the key modernisation priorities for 2025-2030?",
        "What concerns did the Parliamentary Standing Committee raise?",
        "How has the capital expenditure share evolved?",
        "Summarise the main recommendations regarding indigenisation.",
    ]

    st.markdown("**Try an example:**")
    cols = st.columns(len(examples))
    for i, ex in enumerate(examples):
        if cols[i].button(f"Q{i+1}", help=ex, use_container_width=True):
            st.session_state["rag_question"] = ex

    question = st.text_input(
        "Your question",
        value=st.session_state.get("rag_question", ""),
        placeholder="e.g. What is the capital outlay mentioned for 2024-25?",
    )

    col_q, col_s = st.columns([3, 1])
    with col_q:
        ask = st.button("Ask", type="primary", use_container_width=True)
    with col_s:
        show_sources = st.checkbox("Show retrieved chunks", value=True)

    if ask and question.strip():
        with st.spinner("Retrieving relevant documents and generating answer..."):
            answer = rag.query(question.strip())
            st.markdown("### Answer")
            st.markdown(answer)

            if show_sources:
                st.markdown("### Retrieved Context")
                chunks = rag.get_relevant_chunks(question.strip())
                for i, chunk in enumerate(chunks, 1):
                    with st.expander(f"Chunk {i}"):
                        st.markdown(chunk)

    st.markdown("---")
    st.subheader("📄 Document Summarization")
    uploaded = st.file_uploader("Upload a budget-related text file for LLM summarization", type=["txt"])
    if uploaded is not None:
        text = uploaded.read().decode("utf-8", errors="ignore")
        if st.button("Summarize Document"):
            with st.spinner("Generating summary..."):
                summary = rag.summarize_document(text)
                st.markdown("### Summary")
                st.write(summary)

# =============================================================================
# TAB 4 – Benchmark Dashboard (Power BI style)
# =============================================================================
with tab4:
    st.subheader("📊 Forecast vs Analyst Projections Dashboard")
    st.markdown(
        "Interactive benchmarking of model forecasts against **GlobalData** and **Janes** style projections. "
        "The underlying data is also exported in a Power-BI-ready format."
    )

    powerbi_df = load_powerbi_data()
    hist = load_historical()
    analyst = load_analyst()

    # KPI row
    k1, k2, k3, k4 = st.columns(4)
    last_actual = hist["Defence_Budget_INR_Crore"].iloc[-1]
    cons_2030 = analyst["Consensus_Projection_INR_Crore"].iloc[-1]
    cagr = ((cons_2030 / last_actual) ** (1 / 5) - 1) * 100

    k1.metric("2025 Actual", f"₹{last_actual/100000:.2f} Lakh Cr")
    k2.metric("2030 Consensus", f"₹{cons_2030/100000:.2f} Lakh Cr")
    k3.metric("Implied 5-yr CAGR", f"{cagr:.1f}%")
    k4.metric("Sources", "GlobalData • Janes • Models")

    # Combined view
    if "combined_fc" in st.session_state:
        fc = st.session_state["combined_fc"]
        fig = go.Figure()

        fig.add_trace(go.Scatter(
            x=hist["Year"], y=hist["Defence_Budget_INR_Crore"],
            name="Historical Actual", line=dict(color="#0B3D5C", width=3),
        ))

        for col, name, style in [
            ("XGBoost_Forecast", "XGBoost (AI)", dict(width=3, color="#E67E22")),
            ("Prophet_Forecast", "Prophet", dict(dash="dot", color="#8E44AD")),
            ("ARIMA_Forecast", "ARIMA", dict(dash="dash", color="#3498DB")),
        ]:
            if col in fc.columns:
                fig.add_trace(go.Scatter(x=fc["Year"], y=fc[col], name=name, line=style))

        fig.add_trace(go.Scatter(
            x=analyst["Year"], y=analyst["GlobalData_Projection_INR_Crore"],
            name="GlobalData", mode="markers+lines",
            marker=dict(symbol="diamond", size=9), line=dict(color="#27AE60"),
        ))
        fig.add_trace(go.Scatter(
            x=analyst["Year"], y=analyst["Janes_Projection_INR_Crore"],
            name="Janes", mode="markers+lines",
            marker=dict(symbol="square", size=9), line=dict(color="#C0392B"),
        ))

        fig.update_layout(
            title="Model Forecasts vs External Analyst Projections (GlobalData / Janes)",
            xaxis_title="Year",
            yaxis_title="Defence Budget (₹ Crore)",
            hovermode="x unified",
            height=550,
            template="plotly_white",
            legend=dict(orientation="h", y=1.08),
        )
        st.plotly_chart(fig, use_container_width=True)

        # Deviation table
        st.subheader("Deviation from Analyst Consensus")
        if "XGBoost_Forecast" in fc.columns and "Consensus_Projection_INR_Crore" in fc.columns:
            dev = fc[["Year", "XGBoost_Forecast", "Consensus_Projection_INR_Crore"]].copy()
            dev["Abs_Diff_Cr"] = dev["XGBoost_Forecast"] - dev["Consensus_Projection_INR_Crore"]
            dev["Pct_Diff"] = (dev["Abs_Diff_Cr"] / dev["Consensus_Projection_INR_Crore"]) * 100
            st.dataframe(
                dev.style.format({
                    "XGBoost_Forecast": "{:,.0f}",
                    "Consensus_Projection_INR_Crore": "{:,.0f}",
                    "Abs_Diff_Cr": "{:,.0f}",
                    "Pct_Diff": "{:+.1f}%",
                }),
                use_container_width=True,
            )
    else:
        st.info("Run the Forecasting Lab first to populate model forecasts on this dashboard.")

    st.markdown("---")
    st.subheader("📁 Power BI Integration")
    st.markdown(
        """
        A ready-to-import dataset has been prepared:

        **File:** `powerbi/budget_for_powerbi.csv`

        **Suggested Power BI steps**
        1. Get Data → Text/CSV → select `budget_for_powerbi.csv`
        2. Create a relationship on `Year` if you add more tables
        3. Build measures:
           - `Total Budget = SUM(Budget_INR_Crore)`
           - `YoY Growth = ...`
        4. Visuals: Line chart (Year vs Budget by Source), KPI cards, variance waterfall
        5. Optional: import the forecast CSVs generated in the Forecasting Lab for full comparison

        See `powerbi/README_PowerBI.md` for a complete dashboard blueprint.
        """
    )

    pb_csv = powerbi_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        "📥 Download Power-BI Ready Dataset",
        pb_csv,
        "budget_for_powerbi.csv",
        "text/csv",
    )

# Footer
st.markdown("---")
st.caption(
    "AI-Driven Defence Budget Forecasting & Allocation Analytics  |  "
    "ARIMA • Prophet • XGBoost + SHAP • LangChain + FAISS RAG  |  "
    "Self Project (Jul'26 – Present)"
)
