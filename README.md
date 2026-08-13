# 🔮 Customer Churn Prediction System

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.1%2B-F7931E.svg)](https://scikit-learn.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.20%2B-FF4B4B.svg)](https://streamlit.io/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

An end-to-end Machine Learning solution designed to predict customer churn probability, identify high-risk accounts, analyze key churn drivers, and provide actionable business retention strategies.

---

## ✨ Key Features

- **Data Preprocessing & Pipeline**: Automated handling of missing values, binary mapping, one-hot encoding, and feature scaling (`StandardScaler`).
- **Algorithm Benchmarking**: Multi-model comparison across 6 algorithms (Logistic Regression, Random Forest, Gradient Boosting, AdaBoost, Decision Tree, Support Vector Machine).
- **Feature Selection & Importance Analysis**: Tree-based feature importance ranking and correlation analysis identifying top churn drivers.
- **Customer Risk Scoring Engine**: Probabilistic risk tiering (**Low**, **Medium**, **High**) with custom automated retention action plans.
- **Interactive Web Interface**: Streamlit web dashboard with real-time risk gauges, single customer prediction forms, batch CSV predictions, and model performance visualizations.
- **Fully Executed Jupyter Notebook**: End-to-end exploratory data analysis (EDA), visualizations, training, and evaluation.

---

## 📁 Repository Structure

```
Customer-Churn-Prediction-System/
├── data/
│   ├── generate_dataset.py     # Synthetic dataset generator script
│   └── telco_churn.csv         # Telco customer churn dataset (7,043 rows)
├── models/
│   ├── churn_model.pkl         # Trained classification model artifact
│   ├── scaler.pkl              # Fitted StandardScaler object
│   ├── feature_names.json      # Trained feature names list
│   ├── model_metrics.json      # Comprehensive evaluation metrics
│   └── feature_importances.json# Feature importance rankings
├── src/
│   ├── data_preprocessing.py   # Data cleaning, encoding, scaling pipeline
│   ├── feature_selection.py    # Feature importance & selection script
│   ├── train.py                # Model training, comparison & tuning script
│   └── predict.py              # Inference & retention strategy generator
├── app.py                      # Interactive Streamlit Web Application
├── build_notebook.py           # Programmatic notebook builder
├── churn_prediction.ipynb      # Fully executed Jupyter Notebook
├── performance_report.md       # Detailed ML performance & business report
├── README.md                   # Project documentation
└── requirements.txt            # Python dependencies
```

---

## 🚀 Quick Start Guide

### 1. Prerequisites & Environment Setup

Ensure Python 3.9+ is installed. Clone the repository and install dependencies:

```bash
git clone https://github.com/your-username/Customer-Churn-Prediction-System.git
cd Customer-Churn-Prediction-System

pip install -r requirements.txt
```

### 2. Generate Dataset & Train Models

Generate dataset and run the training pipeline to generate model artifacts:

```bash
# Generate Telco Churn dataset
python data/generate_dataset.py

# Train models and save artifacts to models/
python src/train.py
```

### 3. Launch Interactive Web App

Run the Streamlit application interface:

```bash
streamlit run app.py
```

Access the interactive dashboard in your web browser at `http://localhost:8501`.

---

## 📊 Model Evaluation Summary

| Model | Accuracy | Recall | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: |
| **Logistic Regression (Tuned)** 🏆 | **0.8339** | **0.5164** | **0.5966** | **0.8724** |
| **Gradient Boosting** | 0.8311 | 0.4955 | 0.5825 | 0.8688 |
| **AdaBoost** | 0.8332 | 0.5104 | 0.5927 | 0.8682 |
| **Random Forest** | 0.8211 | 0.4358 | 0.5368 | 0.8535 |
| **Support Vector Machine** | 0.8211 | 0.4507 | 0.5451 | 0.8455 |
| **Decision Tree** | 0.8169 | 0.5284 | 0.5784 | 0.8247 |

---

## 📋 Deliverables Verification Checklist

- [x] Data Preprocessing Pipeline
- [x] Multi-Model Classification Benchmarking
- [x] Feature Selection & Importance Ranking
- [x] Customer Risk Prediction & Strategy Generator
- [x] Interactive Prediction Interface (`app.py`)
- [x] Trained Machine Learning Model Artifacts (`models/`)
- [x] Fully Executed Jupyter Notebook (`churn_prediction.ipynb`)
- [x] Detailed Performance Report (`performance_report.md`)
- [x] Comprehensive README Documentation (`README.md`)

---

## 📜 License
This project is licensed under the MIT License - see the LICENSE file for details.
