"""
STEP 2: EDA + Feature Engineering
Run after step1.
Command: python step2_eda_features.py
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

os.makedirs('plots', exist_ok=True)

df = pd.read_csv('bnpl_transactions.csv')

# ── EDA ──────────────────────────────────────────────────
print("=" * 50)
print("📊 EXPLORATORY DATA ANALYSIS")
print("=" * 50)
print(f"\nShape         : {df.shape}")
print(f"Missing values:\n{df.isnull().sum()}")
print(f"\nFraud ratio   : {df['is_fraud'].mean()*100:.2f}%")
print(f"\nData types:\n{df.dtypes}")
print(f"\nStats:\n{df[['amount','credit_score','repayment_delays','num_txn_last_hour']].describe()}")

# ── PLOT 1: Fraud Distribution ────────────────────────────
fig, axes = plt.subplots(2, 3, figsize=(16, 10))
fig.suptitle('BNPL Fraud Detection - EDA', fontsize=16, fontweight='bold')

fraud_counts = df['is_fraud'].value_counts()
axes[0,0].pie(fraud_counts, labels=['Legit', 'Fraud'], autopct='%1.1f%%',
              colors=['#2ecc71', '#e74c3c'], startangle=90)
axes[0,0].set_title('Fraud vs Legit Transactions')

# ── PLOT 2: Amount Distribution ───────────────────────────
df[df['is_fraud']==0]['amount'].hist(bins=50, ax=axes[0,1], color='#2ecc71', alpha=0.7, label='Legit')
df[df['is_fraud']==1]['amount'].hist(bins=50, ax=axes[0,1], color='#e74c3c', alpha=0.7, label='Fraud')
axes[0,1].set_title('Transaction Amount Distribution')
axes[0,1].set_xlabel('Amount (₹)')
axes[0,1].legend()

# ── PLOT 3: Hour of Day ───────────────────────────────────
fraud_by_hour = df.groupby('transaction_hour')['is_fraud'].mean()
axes[0,2].bar(fraud_by_hour.index, fraud_by_hour.values, color='#e74c3c', alpha=0.8)
axes[0,2].set_title('Fraud Rate by Hour of Day')
axes[0,2].set_xlabel('Hour')
axes[0,2].set_ylabel('Fraud Rate')

# ── PLOT 4: Credit Score ──────────────────────────────────
df[df['is_fraud']==0]['credit_score'].hist(bins=40, ax=axes[1,0], color='#2ecc71', alpha=0.7, label='Legit')
df[df['is_fraud']==1]['credit_score'].hist(bins=40, ax=axes[1,0], color='#e74c3c', alpha=0.7, label='Fraud')
axes[1,0].set_title('Credit Score Distribution')
axes[1,0].legend()

# ── PLOT 5: Merchant Category ─────────────────────────────
fraud_by_cat = df.groupby('merchant_category')['is_fraud'].mean().sort_values(ascending=False)
axes[1,1].barh(fraud_by_cat.index, fraud_by_cat.values, color='#e74c3c', alpha=0.8)
axes[1,1].set_title('Fraud Rate by Merchant Category')
axes[1,1].set_xlabel('Fraud Rate')

# ── PLOT 6: Transaction Velocity ─────────────────────────
df[df['is_fraud']==0]['num_txn_last_hour'].hist(bins=20, ax=axes[1,2], color='#2ecc71', alpha=0.7, label='Legit')
df[df['is_fraud']==1]['num_txn_last_hour'].hist(bins=20, ax=axes[1,2], color='#e74c3c', alpha=0.7, label='Fraud')
axes[1,2].set_title('Transaction Velocity (last hour)')
axes[1,2].legend()

plt.tight_layout()
plt.savefig('plots/eda_plots.png', dpi=150, bbox_inches='tight')
plt.close()
print("\n✅ EDA plots saved to plots/eda_plots.png")

# ── FEATURE ENGINEERING ──────────────────────────────────
print("\n" + "=" * 50)
print("⚙️  FEATURE ENGINEERING")
print("=" * 50)

# 1. High risk location flag
risky_locations = ['Unknown_Location', 'Foreign_IP']
df['is_risky_location'] = df['location'].isin(risky_locations).astype(int)

# 2. Late night transaction flag (10pm - 5am)
df['is_late_night'] = df['transaction_hour'].apply(
    lambda h: 1 if h >= 22 or h <= 5 else 0
)

# 3. High velocity flag
df['is_high_velocity'] = (df['num_txn_last_hour'] >= 5).astype(int)

# 4. New account flag (less than 30 days)
df['is_new_account'] = (df['account_age_days'] <= 30).astype(int)

# 5. Low credit score flag
df['is_low_credit'] = (df['credit_score'] < 580).astype(int)

# 6. High amount flag (above 95th percentile)
amount_95 = df['amount'].quantile(0.95)
df['is_high_amount'] = (df['amount'] > amount_95).astype(int)

# 7. Has repayment delays flag
df['has_delays'] = (df['repayment_delays'] > 0).astype(int)

# 8. Weekend transaction
df['is_weekend'] = df['day_of_week'].isin(['Saturday', 'Sunday']).astype(int)

# 9. Risk score (simple composite before ML — used for display)
df['manual_risk_score'] = (
    df['is_risky_location'] * 25 +
    df['is_late_night'] * 15 +
    df['is_high_velocity'] * 20 +
    df['is_new_account'] * 15 +
    df['is_low_credit'] * 15 +
    df['is_high_amount'] * 10
)

df.to_csv('bnpl_features.csv', index=False)

new_features = ['is_risky_location','is_late_night','is_high_velocity',
                'is_new_account','is_low_credit','is_high_amount',
                'has_delays','is_weekend','manual_risk_score']

print(f"\n✅ Added {len(new_features)} new features:")
for f in new_features:
    print(f"   • {f}")

print(f"\n✅ Feature dataset saved: bnpl_features.csv")
print(f"   Total columns: {len(df.columns)}")
