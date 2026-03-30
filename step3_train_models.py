"""
STEP 3: Train ML Models
- Isolation Forest (unsupervised anomaly detection)
- XGBoost Classifier (supervised)
- SMOTE to handle class imbalance
Command: python step3_train_models.py
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pickle
import os

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (classification_report, confusion_matrix,
                             roc_auc_score, roc_curve,
                             precision_recall_curve, average_precision_score)
from xgboost import XGBClassifier
from imblearn.over_sampling import SMOTE

os.makedirs('models', exist_ok=True)
os.makedirs('plots', exist_ok=True)

df = pd.read_csv('bnpl_features.csv')

# ── FEATURE SELECTION ─────────────────────────────────────
FEATURES = [
    'amount', 'credit_score', 'account_age_days',
    'repayment_delays', 'num_txn_last_hour', 'transaction_hour',
    'is_risky_location', 'is_late_night', 'is_high_velocity',
    'is_new_account', 'is_low_credit', 'is_high_amount',
    'has_delays', 'is_weekend'
]
TARGET = 'is_fraud'

X = df[FEATURES]
y = df[TARGET]

print("=" * 55)
print("🤖 MODEL TRAINING")
print("=" * 55)
print(f"\nClass distribution before SMOTE:")
print(f"   Legit : {(y==0).sum()} ({(y==0).mean()*100:.1f}%)")
print(f"   Fraud : {(y==1).sum()} ({(y==1).mean()*100:.1f}%)")

# ── TRAIN / TEST SPLIT ────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ── SMOTE ─────────────────────────────────────────────────
smote = SMOTE(random_state=42)
X_train_sm, y_train_sm = smote.fit_resample(X_train, y_train)

print(f"\nClass distribution after SMOTE:")
print(f"   Legit : {(y_train_sm==0).sum()}")
print(f"   Fraud : {(y_train_sm==1).sum()}")

# ── SCALE ─────────────────────────────────────────────────
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_sm)
X_test_scaled  = scaler.transform(X_test)

# ════════════════════════════════════════════════════════
# MODEL 1: ISOLATION FOREST (Unsupervised)
# ════════════════════════════════════════════════════════
print("\n" + "─" * 55)
print("MODEL 1: Isolation Forest (Unsupervised)")
print("─" * 55)

iso_forest = IsolationForest(
    n_estimators=200,
    contamination=0.08,  # expected fraud rate
    random_state=42,
    n_jobs=-1
)
iso_forest.fit(X_train_scaled)

# Predict: -1 = anomaly (fraud), 1 = normal
iso_pred_raw = iso_forest.predict(X_test_scaled)
iso_pred = np.where(iso_pred_raw == -1, 1, 0)  # convert to 0/1

iso_scores = -iso_forest.score_samples(X_test_scaled)  # higher = more anomalous

print(f"\nIsolation Forest Results:")
print(classification_report(y_test, iso_pred, target_names=['Legit', 'Fraud']))
print(f"AUC-ROC: {roc_auc_score(y_test, iso_scores):.4f}")

# ════════════════════════════════════════════════════════
# MODEL 2: XGBOOST (Supervised)
# ════════════════════════════════════════════════════════
print("\n" + "─" * 55)
print("MODEL 2: XGBoost Classifier (Supervised)")
print("─" * 55)

xgb_model = XGBClassifier(
    n_estimators=300,
    max_depth=6,
    learning_rate=0.05,
    scale_pos_weight=10,   # handles imbalance
    use_label_encoder=False,
    eval_metric='logloss',
    random_state=42,
    n_jobs=-1
)
xgb_model.fit(
    X_train_scaled, y_train_sm,
    eval_set=[(X_test_scaled, y_test)],
    verbose=False
)

xgb_pred  = xgb_model.predict(X_test_scaled)
xgb_proba = xgb_model.predict_proba(X_test_scaled)[:, 1]

print(f"\nXGBoost Results:")
print(classification_report(y_test, xgb_pred, target_names=['Legit', 'Fraud']))
auc = roc_auc_score(y_test, xgb_proba)
ap  = average_precision_score(y_test, xgb_proba)
print(f"AUC-ROC            : {auc:.4f}")
print(f"Average Precision  : {ap:.4f}")

# ── SAVE MODELS ───────────────────────────────────────────
with open('models/xgb_model.pkl',  'wb') as f: pickle.dump(xgb_model,  f)
with open('models/iso_forest.pkl', 'wb') as f: pickle.dump(iso_forest, f)
with open('models/scaler.pkl',     'wb') as f: pickle.dump(scaler,     f)
with open('models/features.pkl',   'wb') as f: pickle.dump(FEATURES,   f)
print("\n✅ Models saved to models/ folder")

# ── PLOTS ─────────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle('XGBoost Model Evaluation', fontsize=14, fontweight='bold')

# Confusion Matrix
cm = confusion_matrix(y_test, xgb_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Reds', ax=axes[0],
            xticklabels=['Legit','Fraud'], yticklabels=['Legit','Fraud'])
axes[0].set_title('Confusion Matrix')
axes[0].set_ylabel('Actual')
axes[0].set_xlabel('Predicted')

# ROC Curve
fpr, tpr, _ = roc_curve(y_test, xgb_proba)
axes[1].plot(fpr, tpr, color='#e74c3c', lw=2, label=f'AUC = {auc:.3f}')
axes[1].plot([0,1],[0,1],'k--', lw=1)
axes[1].set_title('ROC Curve')
axes[1].set_xlabel('False Positive Rate')
axes[1].set_ylabel('True Positive Rate')
axes[1].legend()

# Feature Importance
feat_imp = pd.Series(xgb_model.feature_importances_, index=FEATURES).sort_values(ascending=True)
feat_imp.tail(10).plot(kind='barh', ax=axes[2], color='#e74c3c', alpha=0.8)
axes[2].set_title('Top 10 Feature Importances')
axes[2].set_xlabel('Importance Score')

plt.tight_layout()
plt.savefig('plots/model_evaluation.png', dpi=150, bbox_inches='tight')
plt.close()
print("✅ Model plots saved to plots/model_evaluation.png")

# ── RISK SCORING ──────────────────────────────────────────
print("\n" + "─" * 55)
print("RISK SCORE ENGINE")
print("─" * 55)

df_test = X_test.copy()
df_test['fraud_probability'] = xgb_proba
df_test['risk_score'] = (xgb_proba * 100).round(1)
df_test['risk_label'] = pd.cut(
    df_test['risk_score'],
    bins=[-1, 25, 50, 75, 101],
    labels=['LOW', 'MEDIUM', 'HIGH', 'CRITICAL']
)
df_test['actual_fraud'] = y_test.values
df_test.to_csv('bnpl_predictions.csv', index=False)

print("\nRisk Label Distribution:")
print(df_test['risk_label'].value_counts())
print(f"\n✅ Predictions saved: bnpl_predictions.csv")
print("\n🎉 ALL MODELS TRAINED SUCCESSFULLY!")
