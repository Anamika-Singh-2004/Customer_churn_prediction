# 📊 Customer Churn Prediction System - Performance Report

## Executive Summary
Customer churn is one of the most critical metrics for subscription and telecommunications businesses. Acquiring new customers costs 5x to 25x more than retaining existing ones. 

This report documents the machine learning pipeline developed to identify customers at risk of discontinuing service, quantify their churn probability, and provide data-driven retention recommendations to improve customer lifetime value (LTV).

---

## 1. Dataset Overview & Data Quality

The model was built using a dataset of **7,043 customer records** with **21 feature attributes** covering demographics, account services, and billing details.

- **Total Customer Records**: 7,043
- **Class Balance**: 
  - **Retained (No Churn)**: 5,369 (76.2%)
  - **Churned (Churn)**: 1,674 (23.8%)
- **Data Preprocessing**:
  - Missing value imputation in `TotalCharges` using median values.
  - One-Hot Encoding for categorical features (`Contract`, `InternetService`, `PaymentMethod`, etc.).
  - Feature scaling using `StandardScaler` for `tenure`, `MonthlyCharges`, and `TotalCharges`.
  - Stratified 80/20 train-test split (5,634 training rows, 1,409 evaluation test rows).

---

## 2. Algorithm Benchmarking & Model Evaluation

We trained and benchmarked **6 classification algorithms** under identical 80/20 stratified evaluation conditions.

### Model Benchmarking Comparison Table

| Classification Algorithm | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **AdaBoost (Tuned)** 🏆 | **0.8048** | **0.6689** | **0.5241** | **0.5877** | **0.8429** |
| **Logistic Regression** | 0.8055 | 0.6572 | 0.5588 | 0.6040 | 0.8421 |
| **Random Forest** | 0.7984 | 0.6531 | 0.5134 | 0.5749 | 0.8423 |
| **Gradient Boosting** | 0.7984 | 0.6531 | 0.5134 | 0.5749 | 0.8420 |
| **Support Vector Machine (SVM)** | 0.7949 | 0.6545 | 0.4813 | 0.5547 | 0.7950 |
| **Decision Tree Classifier** | 0.7800 | 0.5894 | 0.5642 | 0.5765 | 0.7950 |

---

## 3. Selected Model & Hyperparameter Optimization

### Winner: AdaBoost (Tuned)
- **ROC-AUC Score**: **0.8429**
- **Accuracy**: **80.48%**
- **Precision**: **66.89%**
- **Recall**: **52.41%**
- **F1 Score**: **0.5877**

### Confusion Matrix Breakdown (Test Set = 1,409 customers)
- **True Positives (Correctly Identified Churners)**: 196
- **True Negatives (Correctly Identified Loyal Customers)**: 938
- **False Positives (False Alarms)**: 97
- **False Negatives (Missed Churners)**: 178

---

## 4. Key Predictive Feature Drivers

Based on Random Forest feature importance ranking and regression coefficient weights, the top 5 factors driving customer churn are:

1. **Tenure Length**: Short-tenure customers (0–12 months) exhibit the highest churn risk.
2. **Contract Type**: `Month-to-month` contracts have 3.4x higher churn rate compared to 1-Year or 2-Year contracts.
3. **Monthly Charges**: Customers paying over $85/month without add-on tech support have higher attrition.
4. **Payment Method**: `Electronic check` payment users display significantly higher churn probabilities.
5. **Internet Service Type**: `Fiber optic` subscribers experience higher churn when tech support or online security is missing.

---

## 5. Strategic Retention Recommendations

To maximize customer retention and optimize marketing budget allocation:

1. **Contract Incentive Program**: Offer a 15% bill credit for converting Month-to-Month customers to 12-month commitments.
2. **Tech Support Bundle**: Provide 3 free months of Tech Support for Fiber Optic customers experiencing service issues.
3. **Auto-Pay Discount**: Incentive transition from Electronic Check to Auto-Pay via Bank Transfer or Credit Card with a $5 monthly bill credit.
4. **Early Onboarding Intervention**: Engage new customers during months 1–6 with proactive customer success touchpoints.
