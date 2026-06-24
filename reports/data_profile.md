# Data Profile Report
## Enterprise Credit Risk Scoring Platform

### Dataset: Home Credit Default Risk

---

## 1. Dataset Overview

| Dataset | Rows | Columns | Key |
|---------|------|---------|-----|
| application_train | 307,511 | 122 | SK_ID_CURR |
| application_test | 48,744 | 121 | SK_ID_CURR |
| bureau | 1,716,428 | 17 | SK_ID_CURR, SK_ID_BUREAU |
| bureau_balance | 27,299,925 | 3 | SK_ID_BUREAU |
| previous_application | 1,670,214 | 37 | SK_ID_CURR, SK_ID_PREV |
| POS_CASH_balance | 10,001,358 | 8 | SK_ID_CURR, SK_ID_PREV |
| installments_payments | 13,605,401 | 8 | SK_ID_CURR, SK_ID_PREV |
| credit_card_balance | 3,840,312 | 23 | SK_ID_CURR, SK_ID_PREV |

---

## 2. Target Variable

- **TARGET = 0**: Loan Repaid (282,686 samples, 91.93%)
- **TARGET = 1**: Default/Difficulty (24,825 samples, 8.07%)
- **Class Imbalance Ratio**: 1:11.4

---

## 3. Feature Types (application_train)

| Type | Count |
|------|-------|
| Numerical (float64) | 65 |
| Numerical (int64) | 41 |
| Categorical (object) | 16 |
| **Total** | **122** |

---

## 4. Missing Value Summary

### High Missing (>40%)
- COMMONAREA_AVG/MODE/MEDI: ~69%
- NONLIVINGAPARTMENTS_AVG/MODE/MEDI: ~68%
- FONDKAPREMONT_MODE: ~65%
- LIVINGAPARTMENTS_AVG/MODE/MEDI: ~64%
- FLOORSMIN_AVG/MODE/MEDI: ~60%
- OWN_CAR_AGE: ~66%
- EXT_SOURCE_1: ~56%

### Moderate Missing (10-40%)
- EXT_SOURCE_3: ~20%
- AMT_GOODS_PRICE: ~0.1%
- AMT_ANNUITY: ~0.004%
- OCCUPATION_TYPE: ~31%

### Key Observations
- External source features have varying missingness
- Building/apartment features have highest missing rates
- Core financial features (income, credit, annuity) are nearly complete

---

## 5. Key Feature Statistics

| Feature | Mean | Std | Min | Max |
|---------|------|-----|-----|-----|
| AMT_INCOME_TOTAL | 168,797 | 237,123 | 25,650 | 117,000,000 |
| AMT_CREDIT | 599,026 | 402,491 | 45,000 | 4,050,000 |
| AMT_ANNUITY | 27,108 | 14,493 | 1,616 | 258,025 |
| DAYS_BIRTH | -16,037 | 4,363 | -25,229 | -7,489 |
| DAYS_EMPLOYED | 63,815 | 141,275 | -17,912 | 365,243 |
| EXT_SOURCE_2 | 0.514 | 0.191 | 0.000 | 0.855 |

---

## 6. Cardinality Analysis

### High Cardinality (>10 unique values)
- ORGANIZATION_TYPE: 58 unique values
- OCCUPATION_TYPE: 18 unique values

### Low Cardinality (≤10 unique values)
- NAME_CONTRACT_TYPE: 2
- CODE_GENDER: 3
- FLAG_OWN_CAR: 2
- FLAG_OWN_REALTY: 2
- NAME_INCOME_TYPE: 8
- NAME_EDUCATION_TYPE: 5
- NAME_FAMILY_STATUS: 6
- NAME_HOUSING_TYPE: 6

---

## 7. Data Quality Issues

1. **DAYS_EMPLOYED anomaly**: 55,374 records have value 365243 (representing unemployed/pension)
2. **Extreme outliers**: AMT_INCOME_TOTAL has max of 117M (likely data entry error)
3. **Binary flag columns**: 21 FLAG_DOCUMENT columns (mostly zeros)
4. **Redundant features**: AVG/MODE/MEDI variants of same building features

---

## 8. Relationships Between Tables

```
application_train/test (SK_ID_CURR)
    │
    ├── bureau (SK_ID_CURR → SK_ID_BUREAU)
    │       └── bureau_balance (SK_ID_BUREAU)
    │
    ├── previous_application (SK_ID_CURR → SK_ID_PREV)
    │       ├── POS_CASH_balance (SK_ID_PREV)
    │       ├── installments_payments (SK_ID_PREV)
    │       └── credit_card_balance (SK_ID_PREV)
```

---

*Generated automatically by the Enterprise Credit Risk Scoring Platform*
