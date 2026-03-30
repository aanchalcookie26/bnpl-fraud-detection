"""
STEP 1: Generate Synthetic BNPL Dataset
Run this file first to create your dataset.
Command: python step1_generate_data.py
"""

import pandas as pd
import numpy as np
from faker import Faker
import random
from datetime import datetime, timedelta

fake = Faker('en_IN')  # Indian locale
np.random.seed(42)
random.seed(42)

# ── CONFIG ──────────────────────────────────────────────
N_TRANSACTIONS = 10000
FRAUD_RATE = 0.08  # 8% fraud (realistic for BNPL)

# ── HELPER DATA ─────────────────────────────────────────
MERCHANTS = {
    'Electronics':  ['Amazon', 'Flipkart', 'Croma', 'Reliance Digital', 'Apple Store'],
    'Fashion':      ['Myntra', 'Ajio', 'Zara', 'H&M', 'Nykaa Fashion'],
    'Grocery':      ['BigBasket', 'Blinkit', 'JioMart', 'Swiggy Instamart', 'Zepto'],
    'Travel':       ['MakeMyTrip', 'Goibibo', 'IRCTC', 'Ola', 'Uber'],
    'Food':         ['Zomato', 'Swiggy', 'Dominos', 'McDonalds', 'Starbucks'],
    'Healthcare':   ['PharmEasy', '1mg', 'Apollo Pharmacy', 'Netmeds', 'Practo'],
    'Gaming':       ['Steam', 'PlayStation', 'Xbox', 'Google Play', 'App Store'],
    'Education':    ['Udemy', 'Coursera', 'Unacademy', 'BYJU\'S', 'upGrad'],
}

DEVICES = ['Android', 'iOS', 'Windows', 'MacOS', 'Unknown']
LOCATIONS = ['Mumbai', 'Delhi', 'Bangalore', 'Hyderabad', 'Chennai',
             'Kolkata', 'Pune', 'Ahmedabad', 'Jaipur', 'Lucknow',
             'Unknown_Location', 'Foreign_IP']  # last 2 = risky

def random_date(start_days_ago=365):
    start = datetime.now() - timedelta(days=start_days_ago)
    return start + timedelta(
        days=random.randint(0, start_days_ago),
        hours=random.randint(0, 23),
        minutes=random.randint(0, 59)
    )

# ── GENERATE TRANSACTIONS ────────────────────────────────
records = []

for i in range(N_TRANSACTIONS):
    is_fraud = 1 if random.random() < FRAUD_RATE else 0

    category = random.choice(list(MERCHANTS.keys()))
    merchant = random.choice(MERCHANTS[category])

    # Fraud patterns: higher amounts, odd hours, risky locations
    if is_fraud:
        amount = round(random.uniform(5000, 80000), 2)   # unusually high
        hour = random.choice([0, 1, 2, 3, 4, 22, 23])   # late night
        location = random.choice(['Unknown_Location', 'Foreign_IP', 'Mumbai', 'Delhi'])
        device = random.choice(['Unknown', 'Android', 'iOS'])
        credit_score = random.randint(300, 580)          # low credit score
        repayment_delays = random.randint(3, 10)         # many delays
        num_transactions_last_hour = random.randint(5, 20)  # velocity spike
        account_age_days = random.randint(1, 30)         # new account
    else:
        amount = round(random.uniform(100, 15000), 2)
        hour = random.randint(8, 21)                     # normal hours
        location = random.choice(LOCATIONS[:10])         # known cities
        device = random.choice(DEVICES[:4])
        credit_score = random.randint(580, 900)
        repayment_delays = random.randint(0, 2)
        num_transactions_last_hour = random.randint(0, 3)
        account_age_days = random.randint(30, 1825)      # established account

    txn_date = random_date()

    records.append({
        'transaction_id':             f'TXN{i+1:06d}',
        'user_id':                    f'USR{random.randint(1, 2000):05d}',
        'amount':                     amount,
        'merchant':                   merchant,
        'merchant_category':          category,
        'transaction_date':           txn_date.strftime('%Y-%m-%d'),
        'transaction_hour':           hour,
        'day_of_week':                txn_date.strftime('%A'),
        'device_type':                device,
        'location':                   location,
        'credit_score':               credit_score,
        'account_age_days':           account_age_days,
        'repayment_delays':           repayment_delays,
        'num_txn_last_hour':          num_transactions_last_hour,
        'is_fraud':                   is_fraud
    })

df = pd.DataFrame(records)
df.to_csv('bnpl_transactions.csv', index=False)

print("✅ Dataset created: bnpl_transactions.csv")
print(f"   Total transactions : {len(df)}")
print(f"   Fraud transactions : {df['is_fraud'].sum()} ({df['is_fraud'].mean()*100:.1f}%)")
print(f"   Legit transactions : {(df['is_fraud']==0).sum()}")
print(f"\n   Columns: {list(df.columns)}")
print(f"\n   Sample data:")
print(df.head(3).to_string())
