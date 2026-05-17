import pandas as pd
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
import sys
import os

# Add parent directory to path to import preprocessing
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from preprocessing.preprocess import preprocess_data

def train_and_evaluate(data_path):
    # 1. Preprocess Data
    print("Preprocessing data...")
    X_train, X_test, y_train, y_test = preprocess_data(data_path)
    
    # 2. Define Models
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
        "XGBoost": XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42)
    }
    
    best_model = None
    best_f1 = 0.0
    
    results = {}
    
    print("\nTraining models...")
    for name, model in models.items():
        print(f"Training {name}...")
        model.fit(X_train, y_train)
        
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]
        
        precision = precision_score(y_test, y_pred)
        recall = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        auc = roc_auc_score(y_test, y_prob)
        
        results[name] = {
            "Precision": precision,
            "Recall": recall,
            "F1-Score": f1,
            "AUC": auc
        }
        
        print(f"  {name} Results -> Precision: {precision:.4f}, Recall: {recall:.4f}, F1: {f1:.4f}, AUC: {auc:.4f}")
        
        if f1 > best_f1:
            best_f1 = f1
            best_model = model
            
    # 3. Save Best Model
    print(f"\nBest Model: {best_model.__class__.__name__} with F1-Score: {best_f1:.4f}")
    
    os.makedirs('models', exist_ok=True)
    joblib.dump(best_model, 'models/fraud_model.pkl')
    print("Best model saved to models/fraud_model.pkl")
    
    return results

if __name__ == "__main__":
    data_path = os.path.join('data', 'transactions.csv')
    if os.path.exists(data_path):
        train_and_evaluate(data_path)
    else:
        print("Data file not found. Run data/generate_mock_data.py first.")
