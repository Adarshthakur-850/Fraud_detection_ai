import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE
import joblib
import os

def load_data(filepath):
    """Load data from CSV file."""
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"File not found: {filepath}")
    return pd.read_csv(filepath)

def preprocess_data(filepath, test_size=0.2, random_state=42):
    """
    Load data, scale Time/Amount, split, and apply SMOTE to training set.
    """
    print("Loading data...")
    df = load_data(filepath)
    
    # Separate features and target
    X = df.drop('Class', axis=1)
    y = df['Class']
    
    # Split data first to avoid data leakage
    print("Splitting data...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    
    # Scaling 'Time' and 'Amount'
    # It's good practice to fit on train and transform on test
    scaler = StandardScaler()
    
    # We only want to scale Time and Amount, V1-V28 are already PCA transformed (roughly scaled)
    # But for consistency, let's scale the columns that aren't scaled.
    # Actually, V1-V28 are usually 0-mean 1-std due to PCA, but let's just scale specific cols if needed.
    # The prompt says "Scale Amount and Time".
    
    cols_to_scale = ['Time', 'Amount']
    
    print("Scaling features...")
    X_train[cols_to_scale] = scaler.fit_transform(X_train[cols_to_scale])
    X_test[cols_to_scale] = scaler.transform(X_test[cols_to_scale])
    
    # Save scaler for inference
    os.makedirs('models', exist_ok=True)
    joblib.dump(scaler, 'models/scaler.pkl')
    print("Scaler saved to models/scaler.pkl")
    
    # Handle Class Imbalance using SMOTE
    print(f"Applying SMOTE... Original fraud ratio: {y_train.mean():.4f}")
    smote = SMOTE(random_state=random_state)
    X_train_resampled, y_train_resampled = smote.fit_resample(X_train, y_train)
    print(f"SMOTE applied. New fraud ratio: {y_train_resampled.mean():.4f}")
    
    return X_train_resampled, X_test, y_train_resampled, y_test

if __name__ == "__main__":
    # Test script usage
    data_path = os.path.join('data', 'transactions.csv')
    if os.path.exists(data_path):
        try:
            X_train, X_test, y_train, y_test = preprocess_data(data_path)
            print("Preprocessing successful.")
            print(f"Train shape: {X_train.shape}, Test shape: {X_test.shape}")
        except Exception as e:
            print(f"Error during preprocessing: {e}")
    else:
        print("Data file not found. Run data/generate_mock_data.py first.")
