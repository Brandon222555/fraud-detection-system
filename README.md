# Fraud Detection System — ML Pipeline & Dashboard

> An end-to-end fraud detection system combining supervised learning (Gradient Boosting) and unsupervised anomaly detection (Isolation Forest) into a real-time scoring ensemble — with a full business case and interactive risk dashboard.

![Dashboard](https://img.shields.io/badge/Dashboard-Interactive%20HTML-blue?style=flat-square)
![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=flat-square&logo=python&logoColor=white)
![AUC](https://img.shields.io/badge/AUC--ROC-0.915-brightgreen?style=flat-square)
![ROI](https://img.shields.io/badge/ROI-1%2C913%25-brightgreen?style=flat-square)

---

## Business Problem

Global payment fraud losses exceed $48B annually. Rule-based systems miss novel patterns; models that optimise for accuracy fail at 1–2% fraud rates. This project builds a production-grade ensemble that catches fraud at high recall while minimising costly false positives — and quantifies the financial return.

---

## System Architecture

```
Raw Transactions
      │
      ▼
Feature Engineering
  ├── Velocity features (1h / 24h / 7d windows)
  ├── Behavioral deviation (amount vs account baseline)
  ├── Device & geo signals (new device, VPN, foreign flag)
  └── Merchant risk encoding
      │
      ▼
┌─────────────────────────────────┐
│  Gradient Boosting (weight: 75%)│  ← Supervised: learns from labelled fraud
│  Isolation Forest  (weight: 25%)│  ← Unsupervised: catches novel anomalies
└─────────────────────────────────┘
      │ Ensemble score
      ▼
3-Tier Decision Engine
  ├── Score ≥ 0.60 → Auto-block
  ├── Score 0.30–0.60 → Manual review queue
  └── Score < 0.30 → Pass
```

---

## Key Results

| Metric | Value |
|--------|-------|
| GBM AUC-ROC | 0.907 |
| Isolation Forest AUC | 0.879 |
| **Ensemble AUC-ROC** | **0.915** |
| Ensemble PR-AUC | 0.317 |
| Recall (at F1-optimal threshold) | 56.0% |
| Dollar-weighted Recall | 61.5% |
| Fraud transactions flagged | 89 |
| Fraud value caught | $20,887 |
| False positive cost | $1,800 |
| **Net value saved** | **$34,282** |
| **ROI** | **1,913%** |

---

## Why Both Models?

| Model | Strength | Weakness |
|-------|----------|---------|
| Gradient Boosting | High precision on known fraud patterns | Blind to novel attack vectors |
| Isolation Forest | Catches anomalies it's never seen | Lower precision, more noise |
| **Ensemble** | **Best of both — known + unknown fraud** | Slightly more complex to tune |

---

## Feature Engineering

Velocity and deviation features provide the majority of predictive signal:

```python
# Velocity: count of transactions per window
txn_count_1h   = count of txns by this account in past 60 minutes
txn_count_24h  = count of txns by this account in past 24 hours
amount_sum_24h = total spend by this account in past 24 hours

# Behavioral deviation
amount_ratio = transaction_amount / account_30day_average
# A ratio > 3 = transaction is 3x larger than normal → high risk

# Combined signals
late_night_flag = hour in [1, 2, 3, 4]   # fraud clusters at 2–5am
foreign_flag    = txn_country != account_home_country
```

**Top features by importance:**
1. Merchant category risk (22.1%)
2. Amount vs account avg (17.8%)
3. Foreign country flag (15.4%)
4. New device flag (13.9%)
5. 1-hour velocity (10.2%)
6. VPN detected (8.1%)

---

## Class Imbalance Strategy

With a 35:1 class imbalance (2.5% fraud rate), standard training fails. This project uses:

1. **Oversampling** — fraud cases duplicated 4× in training to balance the signal
2. **F1-optimised threshold** — decision threshold tuned to maximise F1, not accuracy
3. **PR-AUC as primary metric** — not ROC-AUC, not accuracy
4. **Dollar-weighted recall** — catches the highest-value fraud, not just the most fraud cases

---

## Metrics Used (and why)

| Metric | Why it matters |
|--------|----------------|
| PR-AUC | Primary metric — not distorted by class imbalance |
| Dollar-weighted Recall | Stakeholder-facing — "% of fraud dollars caught" |
| Recall @ fixed Precision | Operational — ties model to review queue capacity |
| ~~Accuracy~~ | ❌ Never used — meaningless at 2.5% fraud rate |

---

## Tech Stack

| Tool | Purpose |
|------|---------|
| Python / NumPy / Pandas | Data generation & wrangling |
| scikit-learn | GBM, Isolation Forest, metrics |
| Chart.js | Interactive dashboard charts |
| Vanilla HTML/CSS/JS | Self-contained dashboard |

---

## Files

```
fraud-detection-system/
├── fraud_dashboard.html     # Interactive 5-tab dashboard (open in browser)
├── fraud_pipeline.py        # Full ML pipeline: transactions → ensemble → stats JSON
└── README.md
```

---

## Running the Pipeline

```bash
# Install dependencies
pip install numpy pandas scikit-learn scipy

# Run full pipeline
python fraud_pipeline.py

# Open dashboard
open fraud_dashboard.html   # macOS
start fraud_dashboard.html  # Windows
```

---

## Dashboard Tabs

| Tab | What you see |
|-----|-------------|
| **Overview** | Risk tier breakdown, score distribution, fraud by merchant category |
| **Model Performance** | ROC + PR curves for all 3 models, confusion matrix, score separation |
| **Feature Importance** | Directional importance bars, key signals, category breakdown |
| **Transaction Table** | Top 100 suspicious transactions, filterable, with decision output |
| **Business Case** | Value flow, ROI, scenarios, payback curve, action playbook |

---

## Production Considerations

This prototype is built for demonstration. A production deployment would add:

- **Feature store** — pre-computed velocity features served at <10ms latency
- **Model retraining** — monthly minimum, triggered by score distribution drift
- **SHAP explainability** — per-decision explanations for regulatory compliance
- **A/B shadow mode** — new model runs alongside old for 2–4 weeks before cutover
- **Feedback loop** — chargeback outcomes fed back as training labels

---

## Extending to Real Data

```python
# Replace synthetic generation with your transaction source:
df = pd.read_sql("""
    SELECT txn_id, account_id, amount, merchant_category,
           txn_country, device_id, created_at, is_fraud
    FROM transactions
    WHERE created_at >= NOW() - INTERVAL '90 days'
""", conn)

# Compute velocity features against this table
# Then run the same pipeline — feature names are identical
```

---

*Built as a data science portfolio project. Demonstrates ensemble modelling, imbalanced classification, and converting model output into a quantified business case.*
