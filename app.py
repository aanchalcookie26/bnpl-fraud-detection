"""
STEP 5: Streamlit Dashboard
Command: streamlit run app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from io import BytesIO
import os

# ── PAGE CONFIG ───────────────────────────────────────────
st.set_page_config(
    page_title="BNPL Fraud Detector",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── CUSTOM CSS ────────────────────────────────────────────
st.markdown("""
<style>
    .main-header {
        font-size: 2.2rem; font-weight: 800;
        background: linear-gradient(90deg, #e74c3c, #c0392b);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    }
    .metric-card {
        background: #1a1a2e; border-radius: 12px; padding: 1rem;
        border-left: 4px solid #e74c3c; margin-bottom: 0.5rem;
    }
    .risk-critical { color: #e74c3c; font-weight: bold; font-size: 1.1rem; }
    .risk-high     { color: #e67e22; font-weight: bold; }
    .risk-medium   { color: #f1c40f; font-weight: bold; }
    .risk-low      { color: #2ecc71; font-weight: bold; }
</style>
""", unsafe_allow_html=True)

# ── LOAD MODELS ───────────────────────────────────────────
@st.cache_resource
def load_models():
    with open('models/xgb_model.pkl', 'rb') as f: model    = pickle.load(f)
    with open('models/scaler.pkl',    'rb') as f: scaler   = pickle.load(f)
    with open('models/features.pkl',  'rb') as f: features = pickle.load(f)
    return model, scaler, features

try:
    model, scaler, FEATURES = load_models()
    models_loaded = True
except:
    models_loaded = False

# ── RISK LABEL ────────────────────────────────────────────
def get_risk_label(score):
    if score >= 75: return "🔴 CRITICAL", "risk-critical"
    if score >= 50: return "🟠 HIGH",     "risk-high"
    if score >= 25: return "🟡 MEDIUM",   "risk-medium"
    return              "🟢 LOW",         "risk-low"

def predict_fraud(df_input):
    X = df_input[FEATURES].copy()
    X_sc = scaler.transform(X)
    proba = model.predict_proba(X_sc)[:, 1]
    df_input = df_input.copy()
    df_input['fraud_probability'] = proba
    df_input['risk_score']        = (proba * 100).round(1)
    df_input['risk_label']        = df_input['risk_score'].apply(
        lambda s: get_risk_label(s)[0]
    )
    return df_input

# ── SIDEBAR ───────────────────────────────────────────────
with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/shield.png", width=60)
    st.title("BNPL Fraud Detector")
    st.markdown("---")

    page = st.radio("Navigate", [
        "🏠 Dashboard Overview",
        "🔍 Single Transaction Check",
        "📂 Bulk CSV Analysis",
        "📊 Model Insights"
    ])

    st.markdown("---")
    if models_loaded:
        st.success("✅ Models loaded")
    else:
        st.error("❌ Models not found\nRun step3_train_models.py first")

    st.caption("BNPL Fraud Detection System v1.0")

# ════════════════════════════════════════════════════════════
# PAGE 1: DASHBOARD OVERVIEW
# ════════════════════════════════════════════════════════════
if page == "🏠 Dashboard Overview":
    st.markdown('<p class="main-header">🛡️ BNPL Fraud Detection System</p>', unsafe_allow_html=True)
    st.markdown("Real-time fraud detection for Buy Now Pay Later transactions using ML")
    st.markdown("---")

    # Load predictions if available
    if os.path.exists('bnpl_predictions.csv'):
        df = pd.read_csv('bnpl_predictions.csv')
        total = len(df)
        fraud_count = (df['actual_fraud'] == 1).sum() if 'actual_fraud' in df.columns else 0
        critical = (df['risk_score'] >= 75).sum()
        high     = ((df['risk_score'] >= 50) & (df['risk_score'] < 75)).sum()
        avg_risk = df['risk_score'].mean()

        # ── KPI CARDS ─────────────────────────────────────
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Transactions", f"{total:,}")
        c2.metric("Fraud Detected",     f"{fraud_count:,}", delta=f"{fraud_count/total*100:.1f}% rate", delta_color="inverse")
        c3.metric("Critical Alerts",    f"{critical:,}", delta="Needs immediate review", delta_color="inverse")
        c4.metric("Avg Risk Score",     f"{avg_risk:.1f}/100")

        st.markdown("---")

        col1, col2 = st.columns(2)

        with col1:
            st.subheader("📊 Risk Level Distribution")
            risk_bins = {
                '🟢 LOW (<25)':      (df['risk_score'] < 25).sum(),
                '🟡 MEDIUM (25-50)': ((df['risk_score'] >= 25) & (df['risk_score'] < 50)).sum(),
                '🟠 HIGH (50-75)':   ((df['risk_score'] >= 50) & (df['risk_score'] < 75)).sum(),
                '🔴 CRITICAL (>75)': (df['risk_score'] >= 75).sum(),
            }
            fig = px.pie(
                values=list(risk_bins.values()),
                names=list(risk_bins.keys()),
                color_discrete_sequence=['#2ecc71','#f1c40f','#e67e22','#e74c3c']
            )
            fig.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            st.subheader("📈 Risk Score Distribution")
            fig2 = px.histogram(df, x='risk_score', nbins=50,
                                color_discrete_sequence=['#e74c3c'])
            fig2.add_vline(x=75, line_dash='dash', line_color='red',   annotation_text='CRITICAL')
            fig2.add_vline(x=50, line_dash='dash', line_color='orange',annotation_text='HIGH')
            fig2.add_vline(x=25, line_dash='dash', line_color='green', annotation_text='LOW')
            fig2.update_layout(paper_bgcolor='rgba(0,0,0,0)', xaxis_title='Risk Score', yaxis_title='Count')
            st.plotly_chart(fig2, use_container_width=True)

        # Recent critical alerts table
        st.subheader("🚨 High Risk Transactions (Risk Score > 75)")
        high_risk = df[df['risk_score'] >= 75].sort_values('risk_score', ascending=False).head(10)
        if not high_risk.empty:
            display_cols = [c for c in ['amount','credit_score','num_txn_last_hour',
                                         'risk_score','risk_label'] if c in high_risk.columns]
            st.dataframe(high_risk[display_cols].reset_index(drop=True),
                        use_container_width=True)
        else:
            st.info("No critical alerts found.")
    else:
        st.warning("⚠️ Run step3_train_models.py first to generate predictions.")
        st.info("After running the script, refresh this page.")

# ════════════════════════════════════════════════════════════
# PAGE 2: SINGLE TRANSACTION CHECK
# ════════════════════════════════════════════════════════════
elif page == "🔍 Single Transaction Check":
    st.markdown('<p class="main-header">🔍 Single Transaction Checker</p>', unsafe_allow_html=True)
    st.markdown("Enter transaction details to instantly check fraud risk")
    st.markdown("---")

    if not models_loaded:
        st.error("Models not loaded. Run step3_train_models.py first.")
    else:
        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Transaction Details")
            amount             = st.number_input("Transaction Amount (₹)", 100.0, 100000.0, 5000.0, 100.0)
            credit_score       = st.slider("Customer Credit Score", 300, 900, 650)
            account_age_days   = st.number_input("Account Age (days)", 1, 3000, 180)
            repayment_delays   = st.number_input("Past Repayment Delays", 0, 20, 0)
            num_txn_last_hour  = st.number_input("Transactions in Last Hour", 0, 30, 1)

        with col2:
            st.subheader("Context")
            transaction_hour   = st.slider("Transaction Hour (0-23)", 0, 23, 14)
            location           = st.selectbox("Location", [
                'Mumbai','Delhi','Bangalore','Hyderabad','Chennai',
                'Kolkata','Pune','Ahmedabad','Unknown_Location','Foreign_IP'
            ])
            device_type        = st.selectbox("Device Type", ['Android','iOS','Windows','MacOS','Unknown'])

        if st.button("🔍 Check for Fraud", type="primary", use_container_width=True):
            risky_locations = ['Unknown_Location', 'Foreign_IP']
            amount_95 = 15000 * 0.95

            input_data = pd.DataFrame([{
                'amount':              amount,
                'credit_score':        credit_score,
                'account_age_days':    account_age_days,
                'repayment_delays':    repayment_delays,
                'num_txn_last_hour':   num_txn_last_hour,
                'transaction_hour':    transaction_hour,
                'is_risky_location':   int(location in risky_locations),
                'is_late_night':       int(transaction_hour >= 22 or transaction_hour <= 5),
                'is_high_velocity':    int(num_txn_last_hour >= 5),
                'is_new_account':      int(account_age_days <= 30),
                'is_low_credit':       int(credit_score < 580),
                'is_high_amount':      int(amount > amount_95),
                'has_delays':          int(repayment_delays > 0),
                'is_weekend':          0
            }])

            result     = predict_fraud(input_data)
            risk_score = result['risk_score'].iloc[0]
            label, css = get_risk_label(risk_score)

            st.markdown("---")
            st.subheader("🎯 Fraud Risk Assessment")

            c1, c2, c3 = st.columns(3)
            c1.metric("Risk Score",       f"{risk_score}/100")
            c2.metric("Risk Level",        label)
            c3.metric("Fraud Probability", f"{result['fraud_probability'].iloc[0]*100:.1f}%")

            # Risk gauge
            fig = go.Figure(go.Indicator(
                mode="gauge+number",
                value=risk_score,
                domain={'x': [0, 1], 'y': [0, 1]},
                title={'text': "Fraud Risk Score"},
                gauge={
                    'axis': {'range': [0, 100]},
                    'bar':  {'color': '#e74c3c' if risk_score > 50 else '#2ecc71'},
                    'steps': [
                        {'range': [0,  25], 'color': '#d5f5e3'},
                        {'range': [25, 50], 'color': '#fef9e7'},
                        {'range': [50, 75], 'color': '#fdebd0'},
                        {'range': [75,100], 'color': '#fadbd8'},
                    ],
                    'threshold': {'line': {'color': 'red', 'width': 4}, 'value': 75}
                }
            ))
            fig.update_layout(height=300, paper_bgcolor='rgba(0,0,0,0)')
            st.plotly_chart(fig, use_container_width=True)

            # Risk factors
            st.subheader("⚠️ Risk Factors Detected")
            flags = {
                "🌍 Risky Location":         input_data['is_risky_location'].iloc[0],
                "🌙 Late Night Transaction":  input_data['is_late_night'].iloc[0],
                "⚡ High Transaction Velocity": input_data['is_high_velocity'].iloc[0],
                "🆕 New Account":             input_data['is_new_account'].iloc[0],
                "📉 Low Credit Score":        input_data['is_low_credit'].iloc[0],
                "💰 Unusually High Amount":   input_data['is_high_amount'].iloc[0],
                "⏰ Repayment History Issues": input_data['has_delays'].iloc[0],
            }
            detected = {k: v for k, v in flags.items() if v == 1}
            if detected:
                for flag in detected:
                    st.warning(flag)
            else:
                st.success("✅ No major risk factors detected")

# ════════════════════════════════════════════════════════════
# PAGE 3: BULK CSV ANALYSIS
# ════════════════════════════════════════════════════════════
elif page == "📂 Bulk CSV Analysis":
    st.markdown('<p class="main-header">📂 Bulk Transaction Analysis</p>', unsafe_allow_html=True)
    st.markdown("Upload a CSV file to screen multiple transactions at once")
    st.markdown("---")

    if not models_loaded:
        st.error("Models not loaded. Run step3_train_models.py first.")
    else:
        st.info("📋 CSV must have columns: amount, credit_score, account_age_days, repayment_delays, num_txn_last_hour, transaction_hour, is_risky_location, is_late_night, is_high_velocity, is_new_account, is_low_credit, is_high_amount, has_delays, is_weekend")

        use_sample = st.checkbox("Use sample dataset (bnpl_features.csv)", value=True)

        if use_sample and os.path.exists('bnpl_features.csv'):
            df = pd.read_csv('bnpl_features.csv').head(500)
            st.success(f"✅ Loaded sample dataset: {len(df)} transactions")
        else:
            uploaded = st.file_uploader("Upload CSV", type=['csv'])
            if uploaded:
                df = pd.read_csv(uploaded)
                st.success(f"✅ Uploaded: {len(df)} transactions")
            else:
                df = None

        if df is not None and st.button("🚀 Run Fraud Detection", type="primary"):
            with st.spinner("Analyzing transactions..."):
                missing = [f for f in FEATURES if f not in df.columns]
                if missing:
                    st.error(f"Missing columns: {missing}")
                else:
                    results = predict_fraud(df)
                    critical_count = (results['risk_score'] >= 75).sum()
                    high_count     = ((results['risk_score'] >= 50) & (results['risk_score'] < 75)).sum()

                    c1, c2, c3 = st.columns(3)
                    c1.metric("Transactions Analyzed", len(results))
                    c2.metric("Critical Risk",  critical_count, delta_color="inverse")
                    c3.metric("High Risk",       high_count,     delta_color="inverse")

                    st.subheader("📋 Results")
                    display = results[['amount','credit_score','risk_score','risk_label']].copy() if 'amount' in results.columns else results[['risk_score','risk_label']]
                    st.dataframe(display.sort_values('risk_score', ascending=False).reset_index(drop=True),
                                use_container_width=True)

                    # Download
                    csv = results.to_csv(index=False).encode('utf-8')
                    st.download_button("⬇️ Download Results CSV", csv,
                                      "fraud_detection_results.csv", "text/csv")

# ════════════════════════════════════════════════════════════
# PAGE 4: MODEL INSIGHTS
# ════════════════════════════════════════════════════════════
elif page == "📊 Model Insights":
    st.markdown('<p class="main-header">📊 Model Insights & Explainability</p>', unsafe_allow_html=True)
    st.markdown("Understand how the fraud detection model makes decisions")
    st.markdown("---")

    tab1, tab2, tab3 = st.tabs(["Model Performance", "SHAP Explanations", "EDA Plots"])

    with tab1:
        if os.path.exists('plots/model_evaluation.png'):
            st.image('plots/model_evaluation.png', use_column_width=True)
        else:
            st.info("Run step3_train_models.py to generate model evaluation plots.")

        st.subheader("📋 Model Details")
        st.markdown("""
        | Component | Detail |
        |-----------|--------|
        | **Primary Model** | XGBoost Classifier |
        | **Secondary Model** | Isolation Forest (Anomaly Detection) |
        | **Imbalance Handling** | SMOTE oversampling |
        | **Explainability** | SHAP (SHapley Additive exPlanations) |
        | **Key Metrics** | AUC-ROC, F1-Score, Precision-Recall |
        """)

    with tab2:
        col1, col2 = st.columns(2)
        with col1:
            if os.path.exists('plots/shap_summary.png'):
                st.image('plots/shap_summary.png', caption='Global Feature Importance', use_column_width=True)
            else:
                st.info("Run step4_shap.py to generate SHAP plots.")
        with col2:
            if os.path.exists('plots/shap_waterfall.png'):
                st.image('plots/shap_waterfall.png', caption='Single Transaction Explanation', use_column_width=True)

    with tab3:
        if os.path.exists('plots/eda_plots.png'):
            st.image('plots/eda_plots.png', use_column_width=True)
        else:
            st.info("Run step2_eda_features.py to generate EDA plots.")
