import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier

def compute_correlations(df, target_col='Churn'):
    """Calculate point-biserial / Pearson correlation of features with Churn."""
    if target_col not in df.columns:
        raise ValueError(f"Target column {target_col} not found in dataframe")
    
    correlations = df.corr()[target_col].drop(target_col).sort_values(ascending=False)
    return correlations

def compute_feature_importances(X_train, y_train, feature_names):
    """
    Train a Random Forest model to calculate feature importances.
    Returns a pandas DataFrame sorted by importance score.
    """
    rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    rf.fit(X_train, y_train)
    
    importances = rf.feature_importances_
    fi_df = pd.DataFrame({
        'Feature': feature_names,
        'Importance': importances
    }).sort_values(by='Importance', ascending=False).reset_index(drop=True)
    
    return fi_df

def select_top_features(fi_df, top_n=15):
    """Return top N feature names based on importance score."""
    top_features = fi_df['Feature'].head(top_n).tolist()
    return top_features

if __name__ == "__main__":
    import os
    import sys
    sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
    from src.data_preprocessing import prepare_train_test_data
    X_train, X_test, y_train, y_test, scaler, features = prepare_train_test_data()
    fi_df = compute_feature_importances(X_train, y_train, features)
    print("Top 10 Important Features:")
    print(fi_df.head(10))

