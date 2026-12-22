# B2B Customer Churn Prediction Engine

An end-to-end machine learning project built on **10,000 B2B vendor accounts** to predict customer churn and generate a prioritized outreach list for retention teams using **Python, Logistic Regression, and Random Forest**.

## Business Problem
Acquiring a new B2B wholesale account is significantly more expensive than retaining an existing one. With ~20% annual account churn, retention teams need an automated way to identify at-risk accounts early based on order frequency, support friction, late deliveries, and contract structure.

## Methodology
1. **Exploratory Data Analysis & Multicollinearity Removal:** Analyzed correlations across 10 numerical account metrics; identified perfect multicollinearity (`r = 1.00`) between `avg_monthly_spend` and `total_annual_spend` and dropped the redundant feature.
2. **Categorical Encoding:** Applied One-Hot Encoding (`drop_first=True`) to `industry` and `contract_type` to prevent the dummy variable trap.
3. **Model Benchmarking:** Split the data 80/20 (stratified) and compared a scaled **Balanced Logistic Regression** baseline against a **Balanced Random Forest** classifier (`n_estimators=200`, `max_depth=10`).
4. **Actionable Retention Output:** Ranked all unseen test accounts by predicted churn probability and exported the Top 50 highest-risk accounts (`prioritized_at_risk_b2b_accounts.csv`) for immediate account-manager outreach.

## Results (2,000 Unseen Test Accounts)

| Model | Accuracy | Churn Recall | ROC-AUC |
| :--- | :---: | :---: | :---: |
| **Logistic Regression (Balanced)** | 80.05% | **77.86%** | **0.8749** |
| **Random Forest (Balanced)** | **82.25%** | 64.43% | 0.8584 |

* **Model Trade-off:** Logistic Regression captured higher Churn Recall (**77.86%**) and ROC-AUC (**0.8749**) due to the strong additive nature of churn drivers, while Random Forest delivered higher overall accuracy (**82.25%**).
* **Retention Impact:** The top 10 highest-risk accounts flagged by the model achieved a **100% hit rate (10/10 actual churn)**, enabling retention teams to focus outreach where it matters most.

## Visuals

### Multicollinearity Check (Correlation Heatmap)
![Correlation Heatmap](correlation_heatmap.png)

### ROC-AUC Comparison
![ROC-AUC Curve](churn_roc_comparison.png)

### Confusion Matrix (Random Forest)
![Confusion Matrix](churn_confusion_matrix.png)

### Top 10 Drivers of B2B Churn
![Feature Importance](churn_feature_importance.png)

## Tech Stack
* **Language:** Python
* **Libraries:** Pandas, NumPy, Scikit-learn, Matplotlib, Seaborn

## How to Run
```bash
pip install -r requirements.txt
