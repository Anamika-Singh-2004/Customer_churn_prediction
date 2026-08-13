import os
import sys
import json
import joblib
import pandas as pd
import numpy as np

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.data_preprocessing import transform_new_sample

def load_churn_artifacts(models_dir="models"):
    """Load pre-trained model, feature scaler, and feature metadata."""
    model_path = os.path.join(models_dir, "churn_model.pkl")
    scaler_path = os.path.join(models_dir, "scaler.pkl")
    features_path = os.path.join(models_dir, "feature_names.json")

    if not (os.path.exists(model_path) and os.path.exists(scaler_path) and os.path.exists(features_path)):
        raise FileNotFoundError("Model artifacts not found. Please run 'python src/train.py' first.")

    model = joblib.load(model_path)
    scaler = joblib.load(scaler_path)
    with open(features_path, "r") as f:
        feature_names = json.load(f)

    return model, scaler, feature_names

def generate_retention_recommendations(customer_dict, churn_prob, risk_level):
    """Generate personalized business retention strategies based on customer risk drivers."""
    recommendations = []

    if risk_level == "Low":
        recommendations.append("Customer shows stable loyalty. Send standard quarterly check-in newsletter.")
        recommendations.append("Consider enrolling in VIP reward tier for continued retention.")
        return recommendations

    # Risk drivers analysis
    contract = customer_dict.get('Contract', 'Month-to-month')
    tech_support = customer_dict.get('TechSupport', 'No')
    internet = customer_dict.get('InternetService', 'Fiber optic')
    payment = customer_dict.get('PaymentMethod', 'Electronic check')
    monthly_charges = customer_dict.get('MonthlyCharges', 70)
    tenure = customer_dict.get('tenure', 6)

    if contract == 'Month-to-month':
        recommendations.append("Offer 15% discount for upgrading to a 1-Year or 2-Year annual contract.")
    
    if tech_support in ['No', 'No internet service'] and internet != 'No':
        recommendations.append("Offer 3 months of free Premium TechSupport to resolve technical friction.")
        
    if payment == 'Electronic check':
        recommendations.append("Promote Auto-Pay (Bank Transfer/Credit Card) with a $5 monthly bill credit.")
        
    if monthly_charges > 85:
        recommendations.append("Review high billing tier; provide a targeted service bundle optimization discount.")

    if tenure < 12:
        recommendations.append("Initiate proactive Onboarding Specialist outreach for new customer support.")

    if not recommendations:
        recommendations.append("Contact customer directly to offer a customized loyalty retention package.")

    return recommendations

def predict_customer_churn(customer_data, model=None, scaler=None, feature_names=None, models_dir="models"):
    """
    Predict churn probability, risk tier, and retention strategies for input customer data.
    `customer_data` can be a dictionary or a pandas DataFrame.
    """
    if model is None or scaler is None or feature_names is None:
        model, scaler, feature_names = load_churn_artifacts(models_dir)

    if isinstance(customer_data, dict):
        raw_df = pd.DataFrame([customer_data])
    else:
        raw_df = customer_data.copy()

    # Preprocess & align features
    X_processed = transform_new_sample(raw_df, scaler, feature_names)

    # Predict probability
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(X_processed)[:, 1]
    else:
        probabilities = model.predict(X_processed).astype(float)

    results = []
    for idx, prob in enumerate(probabilities):
        prob_val = round(float(prob), 4)
        churn_pred = int(prob_val >= 0.5)

        if prob_val < 0.30:
            risk_level = "Low"
        elif prob_val <= 0.65:
            risk_level = "Medium"
        else:
            risk_level = "High"

        customer_row = raw_df.iloc[idx].to_dict() if isinstance(raw_df, pd.DataFrame) else customer_data
        recs = generate_retention_recommendations(customer_row, prob_val, risk_level)

        results.append({
            'churn_prediction': 'Yes' if churn_pred == 1 else 'No',
            'churn_probability': prob_val,
            'churn_score_percentage': f"{round(prob_val * 100, 1)}%",
            'risk_level': risk_level,
            'recommendations': recs
        })

    return results if len(results) > 1 or not isinstance(customer_data, dict) else results[0]

if __name__ == "__main__":
    test_sample = {
        'gender': 'Male',
        'SeniorCitizen': 0,
        'Partner': 'No',
        'Dependents': 'No',
        'tenure': 2,
        'PhoneService': 'Yes',
        'MultipleLines': 'No',
        'InternetService': 'Fiber optic',
        'OnlineSecurity': 'No',
        'OnlineBackup': 'No',
        'DeviceProtection': 'No',
        'TechSupport': 'No',
        'StreamingTV': 'Yes',
        'StreamingMovies': 'Yes',
        'Contract': 'Month-to-month',
        'PaperlessBilling': 'Yes',
        'PaymentMethod': 'Electronic check',
        'MonthlyCharges': 95.50,
        'TotalCharges': 191.00
    }
    try:
        res = predict_customer_churn(test_sample)
        print("Prediction Result:")
        print(json.dumps(res, indent=4))
    except Exception as e:
        print("Prediction check:", str(e))
