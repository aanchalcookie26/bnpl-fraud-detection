# 🛡️ BNPL Fraud Detection System

An end-to-end Machine Learning system to detect fraudulent Buy Now Pay Later transactions in real time.

## 📁 Project Structure

```
bnpl_project/
├── step1_generate_data.py   # Generate synthetic dataset
├── step2_eda_features.py    # EDA + Feature Engineering
├── step3_train_models.py    # Train Isolation Forest + XGBoost
├── step4_shap.py            # SHAP Explainability
├── app.py                   # Streamlit Dashboard
├── requirements.txt         # All dependencies
├── models/                  # Saved model files (auto-created)
└── plots/                   # Generated plots (auto-created)
```

## 🚀 HOW TO RUN (Step by Step)

### Step 0: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 1: Generate Dataset
```bash
python step1_generate_data.py
```
Creates: `bnpl_transactions.csv` (10,000 synthetic transactions)

### Step 2: EDA + Feature Engineering
```bash
python step2_eda_features.py
```
Creates: `bnpl_features.csv` + `plots/eda_plots.png`

### Step 3: Train Models
```bash
python step3_train_models.py
```
Creates: `models/` folder with trained models + `plots/model_evaluation.png`

### Step 4: SHAP Explainability
```bash
python step4_shap.py
```
Creates: SHAP plots in `plots/` folder

### Step 5: Launch Dashboard
```bash
streamlit run app.py
```
Opens: `http://localhost:8501`

---

## 🛠️ Tech Stack

| Category | Tools |
|----------|-------|
| Data Generation | Faker, NumPy |
| Data Processing | Pandas, NumPy |
| ML Models | Scikit-learn, XGBoost |
| Imbalance | SMOTE (imbalanced-learn) |
| Explainability | SHAP |
| Dashboard | Streamlit, Plotly |
| Visualization | Matplotlib, Seaborn |

## 🤖 Models Used

- **Isolation Forest** — Unsupervised anomaly detection (no labels needed)
- **XGBoost Classifier** — Supervised fraud classification with SMOTE

## 📊 Key Features Engineered

- Transaction velocity (# transactions in last hour)
- Late night flag (10pm–5am)
- Risky location flag (Unknown/Foreign IP)
- New account flag (< 30 days old)
- Low credit score flag (< 580)
- High amount flag (> 95th percentile)
- Repayment delay history

## ☁️ Deploy to Streamlit Cloud (Free)

1. Push this project to GitHub
2. Go to https://share.streamlit.io
3. Connect your GitHub repo
4. Set main file as `app.py`
5. Click Deploy → Get your public URL!

## 💡 Business Use Case

BNPL fraud costs the industry billions annually. This system:
- Detects fraud in real time before payment is processed
- Explains WHY a transaction was flagged (SHAP)
- Assigns risk scores (0-100) for easy triage
- Handles class imbalance (fraud is rare — only 8%)

## 👩‍💻 Author
Aanchal Sharma — B.Tech ECE, 3rd Year
DSE Project | LCA 2
