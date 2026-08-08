# Banking Credit Risk Analytics & Default Prediction

## 1. Project Overview

This project analyzes historical credit-card customer data to identify patterns associated with credit-card default and build a machine-learning model to estimate default risk.

The project combines:

- Python
- Pandas
- Matplotlib
- Seaborn
- SQL
- SQLite
- Scikit-learn
- Random Forest
- Logistic Regression
- Streamlit

The objective is to transform raw customer and repayment data into actionable business insights and a predictive credit-risk model.

---

## 2. Business Problem

Financial institutions need to identify customers who may be at higher risk of default.

The main business questions addressed in this project are:

1. What is the overall credit-card default rate?
2. How does default rate vary with repayment behavior?
3. How does default rate vary across credit-limit segments?
4. Which customer groups show higher observed default rates?
5. Which features are most useful for predicting default?
6. Can machine learning identify customers at higher risk of default?

---

## 3. Dataset

The dataset contains historical credit-card customer information.

After removing duplicate records:

- Customers: 29,965
- Features: 23
- Target: `default`

The target variable is:

```text
default = 0 → No default
default = 1 → Default
```

### Main feature categories

**Customer information**
- Credit limit
- Sex
- Education
- Marriage
- Age

**Repayment status**
- `pay_sep`, `pay_aug`, `pay_jul`, `pay_jun`, `pay_may`, `pay_apr`

These represent repayment status across six months, coded as:

| Value | Meaning |
|---|---|
| -1 | Paid in full / paid duly |
| 0 | Revolving credit used, minimum payment made |
| 1 | Payment delayed 1 month |
| 2 | Payment delayed 2 months |
| 3+ | Payment delayed 3+ months |

This encoding matters for interpreting Section 7 — a value of 0 is not "no activity," it reflects revolving balance behavior, which is why it does not carry the lowest default rate in the data.

**Bill amounts**
- `bill_sep`, `bill_aug`, `bill_jul`, `bill_jun`, `bill_may`, `bill_apr`

**Payment amounts**
- `payment_sep`, `payment_aug`, `payment_jul`, `payment_jun`, `payment_may`, `payment_apr`

---

## 4. Data Cleaning

Initial dataset:

- 30,000 rows
- 24 columns

Data quality checks showed:

- Missing values: 0
- Duplicate rows: 35

The duplicate records were removed.

Final dataset:

- 29,965 rows
- 24 columns

The cleaned dataset was saved as:

```text
data/credit_default_cleaned.csv
```

---

## 5. Exploratory Data Analysis

### Overall Default Distribution

The dataset contains approximately:

- 77.9% non-default customers
- 22.1% default customers

Therefore, the target variable is imbalanced. This is important because accuracy alone is not sufficient for evaluating the model (see Section 15).

---

## 6. Default Rate by Credit Limit

Customers were divided into five credit-limit groups.

Observed default rates:

| Credit Segment | Customers | Default Rate |
|---|---|---|
| Low | 7,673 | 31.79% |
| Medium-Low | 4,817 | 25.83% |
| Medium | 6,114 | 19.87% |
| Medium-High | 5,412 | 16.87% |
| High | 5,949 | 13.77% |

**Insight:** Lower credit-limit segments showed higher observed default rates in this dataset. This represents an observed association and should not be interpreted as proof that a lower credit limit causes default.

---

## 7. Default Rate by Repayment Status

September repayment status (`pay_sep`) was the single strongest predictor identified in the exploratory analysis — a finding later confirmed by feature importance in Section 19.

| September Status | Customers | Default Rate |
|---|---|---|
| -1 (paid duly) | 5,682 | 16.79% |
| 0 (revolving, min. paid) | 14,737 | 12.81% |
| 1 (1 month delayed) | 3,667 | 34.03% |
| 2 (2 months delayed) | 2,666 | 69.13% |
| 3 (3 months delayed) | 322 | 75.78% |

**Note on the -1 vs. 0 pattern:** customers who paid in full (-1) show a *higher* default rate than customers carrying a revolving balance (0). This is counterintuitive at first glance, but is consistent with the coding: "0" reflects customers making regular minimum payments on an ongoing balance, while "-1" is a small, less homogeneous group that includes customers with irregular account activity. This pattern is worth flagging for anyone using this feature directly, rather than treating it as a simple ordinal risk scale.

Beyond that, the relationship is what you'd expect: each additional month of payment delay corresponds to a large, consistent increase in default rate, growing from ~13% (no delay) to over 75% (three months delayed).

---

## 8. Credit Segment + Repayment Status

A combined analysis of credit segment and repayment status showed even stronger differences than either variable alone:

- **Low credit segment + `pay_sep` = 3** → 77.17% default rate
- **High credit segment + `pay_sep` = 0** → 7.33% default rate

That's a roughly 70-point swing in observed default rate depending on which combination a customer falls into — far larger than the spread produced by either variable in isolation (Sections 6 and 7). This is the core justification for the segmentation recommendation in Section 21.

Groups with fewer observations were filtered using:

```sql
HAVING COUNT(*) >= 50
```

to avoid over-interpreting very small groups.

---

## 9. Age Analysis

Observed default rates by age group:

| Age Group | Customers | Default Rate |
|---|---|---|
| 18–25 | 3,868 | 26.65% |
| 26–35 | 12,919 | 19.85% |
| 36–45 | 8,512 | 21.80% |
| 46–55 | 3,822 | 24.96% |
| 56+ | 844 | 26.54% |

The 18–25 and 56+ groups showed higher observed default rates than the 26–35 group. The smaller sample size of the 56+ group (844 customers, vs. 12,919 in the largest group) means this result should be interpreted cautiously.

---

## 10. Payment Ratio Analysis (Exploratory — Not Used in Final Model)

A derived feature was tested during EDA:

```text
payment_ratio = payment_sep / bill_sep
```

This measures the September payment relative to the September bill. Customers with zero September bills were assigned a missing ratio to avoid division by zero.

The analysis showed extreme outlier values in this ratio, causing a large gap between the mean and median — meaning the raw feature was noisy and not immediately usable in that form.

**Outcome:** this feature was **not included** in the final Random Forest model (it does not appear in the Section 19 feature importance ranking). It's documented here as an exploratory step and a candidate for future feature engineering — for example, winsorizing or capping extreme values before reintroducing it (see Section 23).

---

## 11. SQL Analysis

The cleaned dataset was loaded into SQLite.

Database:

```text
data/credit_risk.db
```

Main SQL concepts used:

- `SELECT`
- `COUNT`
- `AVG`
- `GROUP BY`
- `ORDER BY`
- `CASE WHEN`
- `HAVING`

**Example business query:**

```sql
SELECT
    pay_sep,
    COUNT(*) AS customers,
    ROUND(AVG("default") * 100, 2) AS default_rate
FROM credit_customers
GROUP BY pay_sep
ORDER BY default_rate DESC;
```

This query calculates the number of customers and observed default rate for every repayment-status category, and produced the results shown in Section 7.

---

## 12. Machine Learning

The target variable was `default`. All other variables (excluding the exploratory `payment_ratio` feature — see Section 10) were used as predictive features.

The dataset was divided into:

- 80% training data
- 20% testing data

`stratify=y` was used to preserve the default/non-default distribution across the train and test sets, given the class imbalance noted in Section 5.

---

## 13. Data Preprocessing

Categorical variables — `sex`, `education`, `marriage` — were processed using **One-Hot Encoding**.

Numerical variables were standardized using **StandardScaler**.

A Scikit-learn **Pipeline** was used to combine preprocessing and model training. This approach reduces the risk of data leakage and keeps preprocessing consistent between training and prediction.

---

## 14. Logistic Regression Baseline

The first model was Logistic Regression.

Performance using the default classification threshold of 0.50:

| Metric | Score |
|---|---|
| Accuracy | 81.41% |
| Precision | 72.94% |
| Recall | 25.41% |
| F1 Score | 37.70% |
| ROC-AUC | 71.87% |

**Interpretation:** Although accuracy was above 80%, recall was only 25.41% — the model missed a substantial proportion of actual defaulters. Because identifying risky customers is the actual point of a credit-risk model, accuracy alone was not considered sufficient (consistent with the imbalance concern raised in Section 5).

---

## 15. Classification Threshold Analysis

The Logistic Regression threshold was reduced from 0.50 to 0.30.

At threshold 0.30:

| Metric | Score |
|---|---|
| Accuracy | 79.86% |
| Precision | 55.61% |
| Recall | 44.49% |
| F1 Score | 49.43% |

Lowering the threshold increased recall but reduced precision — a direct demonstration of the precision-recall trade-off that motivates the more systematic threshold search in Section 17.

---

## 16. Random Forest

A Random Forest classifier was trained using:

```text
n_estimators = 300
class_weight = balanced
random_state = 42
```

Performance at the default threshold of 0.50:

| Metric | Logistic Regression | Random Forest |
|---|---|---|
| Accuracy | 81.41% | 79.91% |
| Precision | 72.94% | 55.33% |
| Recall | 25.41% | 47.74% |
| F1 Score | 37.70% | 51.26% |
| ROC-AUC | 71.87% | 76.39% |

Random Forest provided better recall, F1 score, and ROC-AUC. Although its accuracy was slightly lower, it was more useful for identifying potential defaulters.

---

## 17. Threshold Optimization

Several Random Forest probability thresholds were evaluated:

| Threshold | Precision | Recall | F1 |
|---|---|---|---|
| 0.20 | 29.7% | 86.3% | 44.2% |
| 0.25 | 33.6% | 78.4% | 47.0% |
| 0.30 | 38.3% | 70.7% | 49.7% |
| 0.35 | 43.3% | 63.0% | 51.3% |
| **0.40** | **48.1%** | **57.7%** | **52.4%** |
| 0.45 | 51.5% | 52.3% | 51.9% |
| 0.50 | 55.0% | 47.9% | 51.2% |

A threshold of **0.40** produced the highest F1 score and was selected as the project's operating classification threshold.

---

## 18. Final Model

**Final model:** Random Forest, classification threshold = 0.40

Final approximate performance:

| Metric | Result |
|---|---|
| Precision | 48.1% |
| Recall | 57.7% |
| F1 Score | 52.4% |
| ROC-AUC | 76.4% |

**Final confusion matrix:**

| | Predicted: No Default | Predicted: Default |
|---|---|---|
| **Actual: No Default** | 3,840 (TN) | 827 (FP) |
| **Actual: Default** | 561 (FN) | 765 (TP) |

- True Negatives = 3,840
- False Positives = 827
- False Negatives = 561
- True Positives = 765

The model identified approximately 57.7% of actual defaulters in the test set.

---

## 19. Feature Importance

The Random Forest identified the following features among the most important:

| Feature | Importance |
|---|---|
| pay_sep | 9.54% |
| credit_limit | 6.12% |
| bill_sep | 6.12% |
| age | 5.93% |
| bill_aug | 5.23% |
| payment_sep | 5.23% |
| payment_aug | 4.97% |
| bill_jul | 4.94% |
| bill_jun | 4.81% |
| bill_may | 4.81% |

These top 10 features account for roughly 58% of total importance. The remaining ~42% is spread across the other repayment-status months (`pay_aug` through `pay_apr`), the remaining bill/payment lags (`bill_apr`, `payment_jul`, `payment_jun`, `payment_may`, `payment_apr`), and the one-hot encoded `sex`, `education`, and `marriage` categories — none of which individually exceeded ~4%.

**`pay_sep` was the most important single feature**, which directly supports the EDA finding in Section 7 that September repayment status is the strongest signal associated with default. Note that feature importance indicates predictive usefulness, not causation.

---

## 20. Streamlit Dashboard

A Streamlit dashboard was developed to provide:

- Total customer count
- Number of defaulters
- Overall default rate
- Average credit limit
- Default rate by credit segment
- Default rate by repayment status
- Default rate by age group
- Interactive customer default-risk prediction

The dashboard uses the trained Random Forest model and the selected 0.40 probability threshold.

---

## 21. Business Recommendations

Based on the analysis:

**1. Prioritize `pay_sep` as an early-warning signal.**
Repayment status in the most recent month was both the strongest EDA finding (Section 7) and the top-ranked model feature (Section 19). Customers moving from on-time/revolving status into any delay category (1+) should trigger closer monitoring, since default rate jumps from ~13% to 34%+ at that transition alone.

**2. Use combined segmentation, not single-variable rules.**
Credit segment and repayment status together produced a ~70-point swing in observed default rate (7.33% for high-limit/no-delay customers vs. 77.17% for low-limit/severely-delayed customers — Section 8), far more separation than either variable alone. Risk tiers should be built on this kind of combination rather than a single cutoff.

**3. Don't rely on accuracy alone.**
Because default is a minority class (~22% of customers, Section 5), recall, precision, F1, and ROC-AUC provide more decision-relevant information than accuracy, which can look strong even when a model misses most actual defaulters (Section 14).

**4. Set the probability threshold according to business cost, not just F1.**
This project selected 0.40 to maximize F1 (Section 17), balancing precision and recall equally. In practice, the right threshold depends on the relative cost of a missed defaulter (false negative) vs. an unnecessarily flagged customer (false positive) — a lower threshold like 0.25–0.30 may be preferable if the cost of missing a defaulter is much higher than the cost of a false flag.

---

## 22. Limitations

This project is an analytical and educational prototype and should not be treated as a production credit-decision system.

Limitations include:

- Historical dataset may not represent current banking customers.
- Observational relationships do not establish causality.
- Feature importance does not imply causal influence.
- Model performance depends on the dataset and train/test split.
- The `payment_ratio` feature (Section 10) was explored but not incorporated into the final model due to unresolved outlier sensitivity.
- Additional financial, behavioral, and demographic information could improve predictions.
- Production deployment would require model monitoring, fairness testing, validation, and regulatory controls.

---

## 23. Future Improvements

Potential improvements include:

- Hyperparameter tuning
- Cross-validation
- XGBoost/Gradient Boosting comparison
- Probability calibration
- SHAP-based explainability
- Automated model monitoring
- Revisiting `payment_ratio` with outlier handling (winsorizing/capping) before reintroducing it as a feature
- More advanced feature engineering
- Cost-sensitive threshold optimization
- Model fairness analysis
- Deployment using a production API

---

## 24. Conclusion

This project demonstrates an end-to-end credit-risk analytics workflow:

```text
Raw Customer Data
        ↓
Data Cleaning
        ↓
Exploratory Data Analysis
        ↓
SQL Business Analysis
        ↓
Feature Preparation
        ↓
Logistic Regression Baseline
        ↓
Random Forest
        ↓
Threshold Optimization
        ↓
Risk Prediction
        ↓
Interactive Streamlit Dashboard
```

The analysis identified **repayment behavior — specifically `pay_sep`** — as the strongest signal associated with credit-card default, a finding that held consistently from initial EDA (Section 7) through combined segmentation (Section 8) to final feature importance (Section 19).

The final Random Forest model achieved approximately **76.4% ROC-AUC** and **57.7% recall** at the selected 0.40 classification threshold.

The project demonstrates practical skills in Python, SQL, exploratory data analysis, machine learning, model evaluation, and business-oriented data interpretation.