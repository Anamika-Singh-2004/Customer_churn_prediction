import os
import sys
import json
import joblib
import pandas as pd
import numpy as np

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, AdaBoostClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
from sklearn.model_selection import GridSearchCV

from src.data_preprocessing import prepare_train_test_data
from src.feature_selection import compute_feature_importances


def evaluate_model(model, X_test, y_test, model_name="Model"):
    """Calculate comprehensive classification metrics for a trained model."""
    y_pred = model.predict(X_test)
    
    if hasattr(model, "predict_proba"):
        y_proba = model.predict_proba(X_test)[:, 1]
    elif hasattr(model, "decision_function"):
        y_proba = model.decision_function(X_test)
    else:
        y_proba = y_pred

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    roc_auc = roc_auc_score(y_test, y_proba)
    cm = confusion_matrix(y_test, y_pred).tolist()

    return {
        'model_name': model_name,
        'accuracy': round(float(acc), 4),
        'precision': round(float(prec), 4),
        'recall': round(float(rec), 4),
        'f1_score': round(float(f1), 4),
        'roc_auc': round(float(roc_auc), 4),
        'confusion_matrix': cm
    }

def train_and_evaluate_all():
    """Train multiple classification algorithms, select the best model, tune and save artifacts."""
    print("Preparing dataset and preprocessing pipeline...")
    X_train, X_test, y_train, y_test, scaler, feature_names = prepare_train_test_data()
    
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42),
        "Gradient Boosting": GradientBoostingClassifier(n_estimators=100, learning_rate=0.1, random_state=42),
        "AdaBoost": AdaBoostClassifier(n_estimators=100, random_state=42),
        "Decision Tree": DecisionTreeClassifier(max_depth=8, random_state=42),
        "Support Vector Machine": SVC(probability=True, kernel='rbf', C=1.0, random_state=42)
    }

    results = []
    trained_models = {}

    print("\n--- Model Training & Comparison ---")
    for name, model in models.items():
        print(f"Training {name}...")
        model.fit(X_train, y_train)
        metrics = evaluate_model(model, X_test, y_test, model_name=name)
        results.append(metrics)
        trained_models[name] = model
        print(f"{name} -> Accuracy: {metrics['accuracy']}, Recall: {metrics['recall']}, F1: {metrics['f1_score']}, ROC-AUC: {metrics['roc_auc']}")

    # Select best model based on ROC-AUC & F1-Score
    results_df = pd.DataFrame(results).sort_values(by=['roc_auc', 'f1_score'], ascending=False)
    best_model_name = results_df.iloc[0]['model_name']
    print(f"\nBest Performing Base Model: {best_model_name}")

    # Hyperparameter Tuning for Best Model
    print(f"\nPerforming Hyperparameter Tuning on {best_model_name}...")
    if best_model_name in ["Random Forest", "Gradient Boosting"]:
        param_grid = {
            'n_estimators': [100, 200],
            'max_depth': [6, 10, 15],
            'min_samples_split': [2, 5]
        }
        base_estimator = RandomForestClassifier(random_state=42) if best_model_name == "Random Forest" else GradientBoostingClassifier(random_state=42)
        grid_search = GridSearchCV(base_estimator, param_grid, cv=3, scoring='roc_auc', n_jobs=-1)
        grid_search.fit(X_train, y_train)
        final_model = grid_search.best_estimator_
        print(f"Best Hyperparameters: {grid_search.best_params_}")
    else:
        final_model = trained_models[best_model_name]

    # Evaluate final tuned model
    final_metrics = evaluate_model(final_model, X_test, y_test, model_name=f"{best_model_name} (Tuned)")
    print(f"\nTuned Final Model Evaluation ({final_metrics['model_name']}):")
    print(f"Accuracy: {final_metrics['accuracy']}")
    print(f"Precision: {final_metrics['precision']}")
    print(f"Recall: {final_metrics['recall']}")
    print(f"F1 Score: {final_metrics['f1_score']}")
    print(f"ROC-AUC: {final_metrics['roc_auc']}")

    # Calculate Feature Importances
    fi_df = compute_feature_importances(X_train, y_train, feature_names)

    # Export Artifacts
    os.makedirs("models", exist_ok=True)
    
    # Save Model and Scaler binaries
    joblib.dump(final_model, os.path.join("models", "churn_model.pkl"))
    joblib.dump(scaler, os.path.join("models", "scaler.pkl"))
    
    # Save metadata JSONs
    with open(os.path.join("models", "feature_names.json"), "w") as f:
        json.dump(feature_names, f, indent=4)
        
    with open(os.path.join("models", "model_metrics.json"), "w") as f:
        json.dump({
            "all_models": results,
            "best_model": final_metrics
        }, f, indent=4)

    fi_df.to_json(os.path.join("models", "feature_importances.json"), orient="records", indent=4)

    print("\nAll model artifacts successfully exported to 'models/' directory!")
    return final_model, final_metrics, results

if __name__ == "__main__":
    train_and_evaluate_all()
