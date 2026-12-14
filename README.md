# Telco Customer Churn Prediction

An end-to-end telecom customer churn analysis and prediction project featuring data cleaning, exploratory data analysis (EDA), machine learning model comparison, SHAP-based model explainability, and an interactive Streamlit application for predicting churn probability.


## Results

Final model: **Logistic Regression** (`C = 10`) in a scikit-learn pipeline, using a **0.30 threshold** instead of 0.50 so fewer churners are missed.

| Metric (test set, 1,409 customers) | Value |
|---|---|
| ROC-AUC | 0.842 |
| Recall (churn) | 0.77 |
| Precision (churn) | 0.53 |
| F1 (churn) | 0.63 |

Logistic Regression, XGBoost and Random Forest scored almost the same in cross-validation (AUC about 0.84), so the simplest one was kept.

## Key findings

- **Customer churn:** Approximately 26.5% of customers have churned, indicating a significant customer retention challenge.
- **Contract type:** Month-to-month customers have the highest churn rate (43%), while two-year contract customers have a churn rate below 3%.
- **Customer tenure:** Churn is concentrated among newer customers, with nearly half of first-year customers leaving. Churn risk generally decreases as customer tenure increases.
- **Model explainability (SHAP):** Tenure is the most influential feature in the Logistic Regression model's predictions, highlighting the importance of early customer retention.

## Business Recommendation
1. Focus on new customers: Introduce onboarding programs, follow-up calls, and early engagement offers to improve retention during the first year.
2. Since Churn risk generally decreases as customer tenure increases -Offer discounts or additional benefits to month-to-month customers to encourage them to switch to one-year or two-year plans.
3. Use the churn prediction model to identify customers with a high probability of leaving and prioritize them for retention programs.
4. Improve customer engagement:feedback,complaints,address recurring issues before customers decide to leave.


## Project structure

```
telco_churn_prediction/
├── .streamlit/
│   └── config.toml
├── apps/
│   └── app.py
├── data/
├── docs/
├── models/
│   └── churn_model.joblib
├── notebooks/
│   ├── data_cleaning.ipynb
│   ├── EDA.ipynb
│   ├── feature_engineering.ipynb
│   ├── base_model.ipynb
│   ├── models.ipynb
│   ├── shap_analysis.ipynb
│   └── threshold.json
├── screenshots/
├── .env
├── requirements.txt
└── README.md
```

## Run it

```bash
pip install -r requirements.txt
streamlit run apps/app.py
```

Run it from the project root. The app loads `models/churn_model.joblib` and `notebooks/threshold.json`. It also reads `clean_data` from `.env` to explain each prediction with SHAP.

## Tech stack

Python, pandas, scikit-learn, XGBoost, SHAP, Streamlit.

## Author's Note
AI tools were used to improve coding efficiency, troubleshoot errors, explore alternative approaches, and optimize the project workflow. They served as a learning aid, not a replacement for my own work. All suggestions were reviewed, tested, and adapted to the project's requirements. 
I made an effort to understand each implementation and take ownership of the final results. This project reflects my hands-on work, learning, and continuous improvements throughout development.
