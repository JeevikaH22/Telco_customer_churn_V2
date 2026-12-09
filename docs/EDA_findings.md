## Key Findings

**Overall:** 26.5% of customers churned (1,869 of 7,043), so the target is moderately imbalanced.

**Strongest drivers** (ranked by Cramér's V)
- **Contract type (V = 0.41):** month-to-month customers churn at 42.7%, versus 11.3% on one-year and 2.8% on two-year contracts.
- **Internet service (V = 0.32):** fiber optic customers churn at 41.9%, versus 19.0% for DSL and 7.4% for customers with no internet.
- **Payment method (V = 0.30):** electronic check users churn at 45.3%, versus 15–19% for every other method.

**Tenure and price**
- **Tenure:** churn falls steadily as customers stay longer: 47.4% (0–12 months), 28.7% (13–24), 20.4% (25–48) and 9.5% (49–72). The median tenure of churners is 10 months, versus 38 for retained customers.
- **Monthly charges:** churners pay more, with a median of $79.65 versus $64.43.
- **Total charges:** churners have much lower totals (median $704 vs $1,680), which mostly reflects their shorter tenure.

**Secondary signals**
- **Support services:** customers without Online Security or Tech Support churn at about 31%, versus about 15% for those with them.
- **Demographics:** senior citizens churn at 41.7% (vs 23.6%), customers without a partner at 33.0% (vs 19.7%), and customers without dependents at 31.3% (vs 15.5%).
- **Paperless billing:** 33.6% churn, versus 16.3% for paper billing.

**No meaningful effect:** Gender (V = 0.008) and PhoneService (V = 0.011) are not significant (p = 0.49 and 0.34).

**Overlap between drivers**
- 78.2% of electronic check users are on month-to-month contracts.
- 54.9% of month-to-month customers use fiber optic.
- So contract, payment method and fiber partly describe the same customers. These findings are associations, not causes, and the model will show each feature's independent contribution.

**Data notes:** there are no IQR outliers in any numeric column. TotalCharges is the only skewed one (0.96), and it is strongly tied to tenure.

**Implications for modeling**
- Drop Gender and PhoneService.
- Be careful with TotalCharges because it overlaps with tenure.
- Expect the highest-risk profile to be a new, month-to-month customer on fiber paying by electronic check.