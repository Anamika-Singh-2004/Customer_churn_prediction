import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib
import os

NUMERICAL_COLS = ['tenure', 'MonthlyCharges', 'TotalCharges']
BINARY_COLS = ['SeniorCitizen', 'Partner', 'Dependents', 'PhoneService', 'PaperlessBilling']
CATEGORICAL_COLS = ['gender', 'MultipleLines', 'InternetService', 'OnlineSecurity', 
                    'OnlineBackup', 'DeviceProtection', 'TechSupport', 
                    'StreamingTV', 'StreamingMovies', 'Contract', 'PaymentMethod']

def load_data(filepath="data/telco_churn.csv"):
    """Load raw dataset from CSV file."""
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Dataset file not found at {filepath}")
    df = pd.read_csv(filepath)
    return df

def clean_data(df):
    """
    Clean raw dataset:
    - Convert TotalCharges to float (handle blank/whitespace values)
    - Impute missing TotalCharges with median
    - Standardize binary columns to 0/1
    """
    df = df.copy()
    
    # Handle TotalCharges missing/whitespace
    if 'TotalCharges' in df.columns:
        df['TotalCharges'] = pd.to_numeric(df['TotalCharges'].astype(str).str.strip(), errors='coerce')
        median_total = df['TotalCharges'].median()
        df['TotalCharges'] = df['TotalCharges'].fillna(median_total)
        
    return df

def encode_features(df):
    """
    Encode binary and categorical variables into numeric form.
    Handles string, object, category, and boolean dtypes robustly across pandas versions.
    """
    df = df.copy()
    
    # Drop customerID if present
    if 'customerID' in df.columns:
        df = df.drop(columns=['customerID'])
        
    # Target encoding if present
    if 'Churn' in df.columns:
        if df['Churn'].dtype == 'object' or str(df['Churn'].dtype).startswith('string'):
            df['Churn'] = df['Churn'].astype(str).str.strip().map({'Yes': 1, 'No': 0, '1': 1, '0': 0})
        elif df['Churn'].dtype == 'bool':
            df['Churn'] = df['Churn'].astype(int)

    # Binary columns mapping
    binary_map = {
        'Yes': 1, 'No': 0, 
        'YES': 1, 'NO': 0,
        'yes': 1, 'no': 0,
        'True': 1, 'False': 0,
        'true': 1, 'false': 0,
        '1': 1, '0': 0,
        1: 1, 0: 0,
        True: 1, False: 0
    }

    for col in BINARY_COLS:
        if col in df.columns:
            if df[col].dtype == 'bool':
                df[col] = df[col].astype(int)
            elif df[col].dtype == 'object' or str(df[col].dtype).startswith(('string', 'category')):
                df[col] = df[col].astype(str).str.strip().map(binary_map).fillna(0).astype(int)
            else:
                df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0).astype(int)

    # One-hot encoding for multi-class categorical variables
    present_cat_cols = [c for c in CATEGORICAL_COLS if c in df.columns]
    if present_cat_cols:
        df = pd.get_dummies(df, columns=present_cat_cols, drop_first=True, dtype=int)

    return df

def prepare_train_test_data(filepath="data/telco_churn.csv", test_size=0.2, random_state=42):
    """
    Full pipeline to load, clean, encode, scale data and return train/test splits.
    """
    raw_df = load_data(filepath)
    cleaned_df = clean_data(raw_df)
    encoded_df = encode_features(cleaned_df)
    
    X = encoded_df.drop(columns=['Churn']).astype(np.float64)
    y = encoded_df['Churn'].astype(int)
    
    feature_names = list(X.columns)
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    
    # Fit StandardScaler on numerical features
    scaler = StandardScaler()
    X_train_scaled = X_train.copy()
    X_test_scaled = X_test.copy()
    
    X_train_scaled[NUMERICAL_COLS] = scaler.fit_transform(X_train[NUMERICAL_COLS])
    X_test_scaled[NUMERICAL_COLS] = scaler.transform(X_test[NUMERICAL_COLS])
    
    return X_train_scaled, X_test_scaled, y_train, y_test, scaler, feature_names

def transform_new_sample(raw_sample_df, scaler, trained_feature_names):
    """
    Transform a single raw observation or DataFrame to match trained feature set.
    """
    df = raw_sample_df.copy()
    df = clean_data(df)
    df = encode_features(df)
    
    # Drop target if accidentally included
    if 'Churn' in df.columns:
        df = df.drop(columns=['Churn'])
        
    # Reindex to ensure all trained dummy columns exist in exact same order
    for col in trained_feature_names:
        if col not in df.columns:
            df[col] = 0
            
    df = df[trained_feature_names]
    
    # Scale numerical columns
    df[NUMERICAL_COLS] = scaler.transform(df[NUMERICAL_COLS])
    
    # Cast all columns to float64 numeric
    df = df.astype(np.float64)
    return df

if __name__ == "__main__":
    X_train, X_test, y_train, y_test, scaler, features = prepare_train_test_data()
    print("Preprocessing completed successfully!")
    print(f"X_train shape: {X_train.shape}, X_test shape: {X_test.shape}")
    print(f"Number of features: {len(features)}")
