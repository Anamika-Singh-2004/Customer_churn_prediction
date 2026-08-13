import nbformat as nbf

nb = nbf.v4.new_notebook()

cells = []

# Title
cells.append(nbf.v4.new_markdown_cell("""# 📊 Customer Churn Prediction System
### Machine Learning Solution for Customer Retention & Risk Analysis

---

## 📌 Project Overview
Customer churn poses a major challenge to subscription and service-based businesses. Predicting customer churn allows business teams to take proactive retention measures before high-risk customers discontinue service.

This notebook covers:
1. **Exploratory Data Analysis (EDA)** & Data Cleaning
2. **Feature Engineering & Preprocessing** (Encoding & Scaling)
3. **Feature Importance & Correlation Analysis**
4. **Benchmarking Multiple Classification Algorithms** (Logistic Regression, Random Forest, Gradient Boosting, AdaBoost, Decision Tree, SVM)
5. **Hyperparameter Tuning & Best Model Export**
6. **Customer Risk Scoring & Retention Recommendations**
"""))

# Imports
cells.append(nbf.v4.new_code_cell("""import os
import sys
import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Set plotting style
sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams["figure.figsize"] = (10, 6)

sys.path.append('.')
from src.data_preprocessing import prepare_train_test_data, load_data, clean_data
from src.feature_selection import compute_correlations, compute_feature_importances
from src.train import train_and_evaluate_all
from src.predict import predict_customer_churn
"""))

# Section 1: EDA
cells.append(nbf.v4.new_markdown_cell("""---
## 1. 🔍 Exploratory Data Analysis (EDA)
Let's inspect the customer churn dataset structure, numerical distributions, and churn target balance.
"""))

cells.append(nbf.v4.new_code_cell("""# Load raw dataset
df = load_data('data/telco_churn.csv')
print(f"Dataset Shape: {df.shape}")
df.head()
"""))

cells.append(nbf.v4.new_code_cell("""# Summary Statistics
df.describe(include='all')
"""))

cells.append(nbf.v4.new_code_cell("""# Target Distribution (Churn Rate)
churn_counts = df['Churn'].value_counts()
print("Churn Breakdown:")
print(churn_counts)

plt.figure(figsize=(7, 5))
sns.countplot(data=df, x='Churn', hue='Churn', palette={'No': '#2ecc71', 'Yes': '#e74c3c'}, legend=False)
plt.title('Customer Churn Class Distribution', fontsize=14, fontweight='bold')
plt.xlabel('Churn Status')
plt.ylabel('Customer Count')
plt.show()
"""))

cells.append(nbf.v4.new_code_cell("""# Churn Rate by Contract Type
plt.figure(figsize=(9, 5))
sns.countplot(data=df, x='Contract', hue='Churn', palette={'No': '#3498db', 'Yes': '#e74c3c'})
plt.title('Churn Rate by Contract Type', fontsize=14, fontweight='bold')
plt.xlabel('Contract Type')
plt.ylabel('Customer Count')
plt.legend(title='Churn')
plt.show()
"""))

# Section 2: Preprocessing
cells.append(nbf.v4.new_markdown_cell("""---
## 2. ⚙️ Data Preprocessing & Train/Test Split
We clean missing values, map binary flags, one-hot encode categorical variables, and apply `StandardScaler` to numerical attributes (`tenure`, `MonthlyCharges`, `TotalCharges`).
"""))

cells.append(nbf.v4.new_code_cell("""X_train, X_test, y_train, y_test, scaler, feature_names = prepare_train_test_data('data/telco_churn.csv')
print(f"X_train shape: {X_train.shape}")
print(f"X_test shape: {X_test.shape}")
print(f"Number of encoded features: {len(feature_names)}")
"""))

# Section 3: Feature Selection
cells.append(nbf.v4.new_markdown_cell("""---
## 3. 🎯 Feature Selection & Importance Ranking
Analyzing tree-based feature importances to identify key drivers influencing customer churn.
"""))

cells.append(nbf.v4.new_code_cell("""fi_df = compute_feature_importances(X_train, y_train, feature_names)

plt.figure(figsize=(10, 8))
sns.barplot(data=fi_df.head(15), x='Importance', y='Feature', hue='Feature', palette='viridis', legend=False)
plt.title('Top 15 Most Important Features for Churn Prediction', fontsize=14, fontweight='bold')
plt.xlabel('Feature Importance Score')
plt.ylabel('Feature')
plt.show()
"""))

# Section 4: Model Benchmarking
cells.append(nbf.v4.new_markdown_cell("""---
## 4. 🚀 Machine Learning Model Benchmarking & Evaluation
We evaluate 6 classification algorithms on Accuracy, Precision, Recall, F1-Score, and ROC-AUC.
"""))

cells.append(nbf.v4.new_code_cell("""final_model, final_metrics, all_results = train_and_evaluate_all()
metrics_df = pd.DataFrame(all_results)
metrics_df
"""))

cells.append(nbf.v4.new_code_cell("""# Model Performance Comparison Chart
plt.figure(figsize=(10, 5))
sns.barplot(data=metrics_df, x='model_name', y='roc_auc', hue='model_name', palette='magma', legend=False)
plt.title('ROC-AUC Score Comparison Across Algorithms', fontsize=14, fontweight='bold')
plt.xlabel('Classification Algorithm')
plt.ylabel('ROC-AUC Score')
plt.ylim(0.7, 1.0)
plt.xticks(rotation=20)
plt.show()
"""))

# Section 5: Risk Prediction & Retention Recommendations
cells.append(nbf.v4.new_markdown_cell("""---
## 5. 💡 Interactive Prediction & Risk Scoring Demonstration
Using the trained model pipeline to evaluate risk for a new customer sample.
"""))

cells.append(nbf.v4.new_code_cell("""sample_customer = {
    'gender': 'Female',
    'SeniorCitizen': 1,
    'Partner': 'No',
    'Dependents': 'No',
    'tenure': 3,
    'PhoneService': 'Yes',
    'MultipleLines': 'No',
    'InternetService': 'Fiber optic',
    'OnlineSecurity': 'No',
    'OnlineBackup': 'No',
    'DeviceProtection': 'No',
    'TechSupport': 'No',
    'StreamingTV': 'Yes',
    'StreamingMovies': 'No',
    'Contract': 'Month-to-month',
    'PaperlessBilling': 'Yes',
    'PaymentMethod': 'Electronic check',
    'MonthlyCharges': 89.00,
    'TotalCharges': 267.00
}

result = predict_customer_churn(sample_customer)
print("=== Churn Risk Prediction Result ===")
print(f"Churn Prediction: {result['churn_prediction']}")
print(f"Probability: {result['churn_score_percentage']}")
print(f"Risk Tier: {result['risk_level']}")
print("\\nActionable Retention Recommendations:")
for i, rec in enumerate(result['recommendations'], 1):
    print(f"  {i}. {rec}")

"""))

nb['cells'] = cells

with open('churn_prediction.ipynb', 'w', encoding='utf-8') as f:
    nbf.write(nb, f)


print("churn_prediction.ipynb created successfully!")
