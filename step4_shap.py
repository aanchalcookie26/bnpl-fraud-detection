"""
STEP 4: SHAP Explainability
Explains WHY the model flagged a transaction as fraud.
Command: python step4_shap.py
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import pickle
import shap
import os

os.makedirs('plots', exist_ok=True)

# Load model and data
with open('models/xgb_model.pkl', 'rb') as f: xgb_model = pickle.load(f)
with open('models/scaler.pkl',    'rb') as f: scaler    = pickle.load(f)
with open('models/features.pkl',  'rb') as f: FEATURES  = pickle.load(f)

df = pd.read_csv('bnpl_features.csv')
X  = df[FEATURES]
X_scaled = scaler.transform(X)

print("=" * 55)
print("🔍 SHAP EXPLAINABILITY ANALYSIS")
print("=" * 55)
print("\nCalculating SHAP values (may take ~30 seconds)...")

# ── SHAP EXPLAINER ────────────────────────────────────────
explainer   = shap.TreeExplainer(xgb_model)
shap_values = explainer.shap_values(X_scaled)

# ── PLOT 1: Global Feature Importance (Summary Plot) ─────
print("\n📊 Generating SHAP Summary Plot...")
plt.figure(figsize=(10, 7))
shap.summary_plot(shap_values, X, feature_names=FEATURES,
                  plot_type='bar', show=False, color='#e74c3c')
plt.title('SHAP Feature Importance - Global (What drives fraud?)', fontsize=13, pad=15)
plt.tight_layout()
plt.savefig('plots/shap_summary.png', dpi=150, bbox_inches='tight')
plt.close()
print("   ✅ Saved: plots/shap_summary.png")

# ── PLOT 2: Beeswarm (Impact Direction) ──────────────────
print("\n📊 Generating SHAP Beeswarm Plot...")
plt.figure(figsize=(10, 7))
shap.summary_plot(shap_values, X, feature_names=FEATURES, show=False)
plt.title('SHAP Value Distribution - Impact on Fraud Prediction', fontsize=13, pad=15)
plt.tight_layout()
plt.savefig('plots/shap_beeswarm.png', dpi=150, bbox_inches='tight')
plt.close()
print("   ✅ Saved: plots/shap_beeswarm.png")

# ── EXPLAIN A SINGLE FRAUD TRANSACTION ───────────────────
print("\n" + "─" * 55)
print("EXPLAINING A SINGLE FRAUD TRANSACTION")
print("─" * 55)

fraud_idx = df[df['is_fraud'] == 1].index[0]
sample    = X.iloc[[fraud_idx]]
sample_sc = scaler.transform(sample)
sv        = explainer.shap_values(sample_sc)[0]

print(f"\nTransaction ID : {df.iloc[fraud_idx]['transaction_id']}")
print(f"Amount         : ₹{df.iloc[fraud_idx]['amount']:,.2f}")
print(f"Location       : {df.iloc[fraud_idx]['location']}")
print(f"Credit Score   : {df.iloc[fraud_idx]['credit_score']}")
print(f"Hour           : {df.iloc[fraud_idx]['transaction_hour']}:00")

print(f"\nTop reasons this was flagged as FRAUD:")
feature_impacts = sorted(zip(FEATURES, sv), key=lambda x: abs(x[1]), reverse=True)
for feat, impact in feature_impacts[:6]:
    direction = "↑ INCREASES fraud risk" if impact > 0 else "↓ DECREASES fraud risk"
    print(f"   {feat:30s} : {impact:+.4f}  ({direction})")

# ── WATERFALL PLOT FOR SINGLE TRANSACTION ────────────────
print("\n📊 Generating SHAP Waterfall Plot...")
explanation = shap.Explanation(
    values=sv,
    base_values=explainer.expected_value,
    data=sample.values[0],
    feature_names=FEATURES
)
plt.figure(figsize=(10, 6))
shap.plots.waterfall(explanation, show=False)
plt.title('Why this transaction was flagged', fontsize=13)
plt.tight_layout()
plt.savefig('plots/shap_waterfall.png', dpi=150, bbox_inches='tight')
plt.close()
print("   ✅ Saved: plots/shap_waterfall.png")

print("\n🎉 SHAP Analysis Complete!")
print("   • shap_summary.png   → Global feature importance")
print("   • shap_beeswarm.png  → Impact direction for all features")
print("   • shap_waterfall.png → Why 1 transaction was flagged")
