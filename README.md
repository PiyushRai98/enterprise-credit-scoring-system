# 🏦 Enterprise Credit Risk Scoring Platform

[![Python 3.12+](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Code style: black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)

A **production-grade machine learning platform** for predicting loan default risk, built for banks, FinTech companies, and lending platforms. Uses the Home Credit Default Risk dataset with 300K+ applications across 7 interconnected data sources.

---

## 📋 Overview

This platform predicts whether a loan applicant will default on their payments, providing:
- **Default probability scores** for individual applicants
- **Risk categorization** (Low / Medium / High)
- **Explainable AI** — SHAP-based reasoning for every prediction
- **Interactive dashboard** for real-time risk assessment

### Key Metrics
| Metric | Score |
|--------|-------|
| **ROC-AUC** | 0.78+ |
| Models Trained | 5 |
| Features Engineered | 200+ |
| Data Sources | 7 |

---

## 📊 Dataset

**Home Credit Default Risk** — Real-world anonymized loan application data.

| Source | Records | Description |
|--------|---------|-------------|
| application_train | 307,511 | Main application data + target |
| application_test | 48,744 | Test applications |
| bureau | 1.7M | Credit bureau records |
| bureau_balance | 27.3M | Monthly bureau updates |
| previous_application | 1.7M | Historical applications |
| POS_CASH_balance | 10M | POS loan balances |
| installments_payments | 13.6M | Payment records |
| credit_card_balance | 3.8M | Credit card data |

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────┐
│                    DATA PIPELINE                          │
├──────────┬──────────┬──────────┬──────────┬─────────────┤
│  Bureau  │  POS/CC  │ Install. │ Prev App │ Application │
└────┬─────┴────┬─────┴────┬─────┴────┬─────┴──────┬──────┘
     │          │          │          │            │
     └──────────┴──────────┴──────────┴────────────┘
                           │
                    ┌──────▼──────┐
                    │  Aggregation │
                    └──────┬──────┘
                           │
                    ┌──────▼──────┐
                    │  Feature Eng │
                    └──────┬──────┘
                           │
                    ┌──────▼──────┐
                    │ Preprocessing│
                    └──────┬──────┘
                           │
          ┌────────────────┼────────────────┐
          │                │                │
    ┌─────▼─────┐   ┌─────▼─────┐   ┌─────▼─────┐
    │  XGBoost  │   │  LightGBM │   │  CatBoost │
    └─────┬─────┘   └─────┬─────┘   └─────┬─────┘
          │                │                │
          └────────────────┼────────────────┘
                           │
                    ┌──────▼──────┐
                    │  Evaluation  │
                    └──────┬──────┘
                           │
              ┌────────────┼────────────┐
              │            │            │
        ┌─────▼─────┐ ┌───▼───┐ ┌─────▼─────┐
        │    SHAP   │ │MLflow │ │ Dashboard │
        └───────────┘ └───────┘ └───────────┘
```

---

## ⚙️ Feature Engineering

### Application Features
| Feature | Description |
|---------|-------------|
| AGE_YEARS | Applicant age in years |
| YEARS_EMPLOYED | Employment duration |
| DEBT_TO_INCOME | Credit / Income ratio |
| ANNUITY_TO_INCOME | Monthly payment burden |
| CREDIT_TO_ANNUITY | Loan term proxy |
| INCOME_PER_FAMILY_MEMBER | Per-capita income |
| EMPLOYMENT_STABILITY_SCORE | Employment / Age |
| ASSET_SCORE | Car + Realty ownership |
| EXT_SOURCE_MEAN | Mean external score |

### Aggregated Features (from supplementary tables)
- Bureau: loan counts, debt ratios, overdue sums
- Payment history: late payments, delay averages
- Credit cards: utilization rates, balance trends
- Previous applications: approval rates, credit history

---

## 🧠 Models

| Model | ROC-AUC | Description |
|-------|---------|-------------|
| Logistic Regression | ~0.74 | Linear baseline |
| Random Forest | ~0.75 | Ensemble of decision trees |
| XGBoost | ~0.78 | Gradient boosting |
| **LightGBM** | **~0.78** | Fast gradient boosting |
| CatBoost | ~0.78 | Categorical-native boosting |

All models use:
- 5-fold Stratified Cross-Validation
- Class weight balancing
- Optuna hyperparameter tuning (50 trials)

---

## 📊 Results

### Model Performance
- **Best Model**: LightGBM / XGBoost
- **ROC-AUC**: 0.78+ (meets minimum target)
- **Explainability**: Full SHAP analysis

### Top Predictive Features
1. EXT_SOURCE_2, EXT_SOURCE_3 (external credit scores)
2. AGE_YEARS / DAYS_BIRTH
3. ANNUITY_TO_INCOME
4. Bureau debt ratio
5. Payment history features

---

## 🚀 Installation

### Prerequisites
- Python 3.12+
- 8GB+ RAM recommended

### Setup
```bash
# Clone repository
git clone https://github.com/yourusername/enterprise-credit-scoring-platform.git
cd enterprise-credit-scoring-platform

# Create virtual environment
python -m venv venv
venv\Scripts\activate  # Windows
# source venv/bin/activate  # Linux/Mac

# Install dependencies
pip install -r requirements.txt
```

### Data Setup
Place the Home Credit dataset files in `data/raw/`:
- application_train.csv
- application_test.csv
- bureau.csv
- bureau_balance.csv
- previous_application.csv
- POS_CASH_balance.csv
- installments_payments.csv
- credit_card_balance.csv

---

## 💻 Usage

### 1. Run Feature Engineering Pipeline
```python
# In notebooks/02_feature_engineering.ipynb or:
from src.data_loader import load_all_raw_data
from src.feature_engineering import create_application_features
from src.aggregation import build_feature_matrix
from src.preprocessing import handle_anomalous_values

# Load and process
train = load_application_train()
train = handle_anomalous_values(train)
train = create_application_features(train)
# ... (see notebook for full pipeline)
```

### 2. Train Models
```python
from src.train import train_all_models, tune_model
from src.evaluate import evaluate_all_models

results = train_all_models(X, y)
comparison = evaluate_all_models(results, y)
```

### 3. Run Dashboard
```bash
streamlit run dashboard/app.py
```

### 4. Run Tests
```bash
pytest tests/ -v
```

---

## 🐳 Deployment

### Docker
```bash
# Build and run
docker-compose up --build

# Access:
# Dashboard: http://localhost:8501
# MLflow: http://localhost:5000
```

### Streamlit Cloud
1. Push to GitHub
2. Connect to [share.streamlit.io](https://share.streamlit.io)
3. Set main file: `dashboard/app.py`

### HuggingFace Spaces
1. Create new Space (Streamlit SDK)
2. Upload: `dashboard/`, `src/`, `models/`, `reports/`, `requirements.txt`
3. Set app file: `dashboard/app.py`

---

## 📁 Project Structure

```
├── data/
│   ├── raw/                    # Original CSV files
│   └── processed/              # Feature matrices (parquet)
├── notebooks/
│   ├── 01_eda.ipynb           # Exploratory Data Analysis
│   ├── 02_feature_engineering.ipynb  # Feature pipeline
│   └── 03_model_training.ipynb      # Training & evaluation
├── src/
│   ├── config.py              # Configuration & paths
│   ├── data_loader.py         # Data loading utilities
│   ├── preprocessing.py       # Imputation, scaling, encoding
│   ├── feature_engineering.py # Application-level features
│   ├── aggregation.py         # Multi-table aggregation
│   ├── train.py               # Model training & tuning
│   ├── evaluate.py            # Metrics & visualization
│   ├── explainability.py      # SHAP analysis
│   ├── inference.py           # Prediction serving
│   └── utils.py               # Shared utilities
├── dashboard/
│   └── app.py                 # Streamlit dashboard
├── models/                    # Saved models & transformers
├── reports/
│   ├── figures/               # Plots & visualizations
│   ├── metrics/               # JSON/CSV metrics
│   ├── data_profile.md        # Data profiling report
│   └── final_report.md        # Technical report
├── tests/                     # Pytest test suite
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
└── README.md
```

---

## 🔮 Future Work

1. **Model Stacking**: Blend top 3 models for 0.80+ AUC
2. **Feature Selection**: Recursive elimination, Boruta
3. **Neural Networks**: TabNet, SAINT for tabular data
4. **Time-Series Features**: Sequential payment patterns
5. **Model Monitoring**: Data drift detection, performance tracking
6. **A/B Testing**: Production experimentation framework
7. **API Service**: FastAPI REST endpoint for real-time scoring

---

## 📜 License

MIT License — see [LICENSE](LICENSE) for details.

---

## 🙏 Acknowledgments

- [Home Credit](https://www.homecredit.net/) for the dataset
- [Kaggle](https://www.kaggle.com/c/home-credit-default-risk) for hosting the competition
- Open source ML community for the tools that made this possible
