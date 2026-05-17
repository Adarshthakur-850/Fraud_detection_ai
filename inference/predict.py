import joblib
import pandas as pd
import numpy as np
import os
import sys

# Add parent directory to path to import preprocessing if needed, 
# although for inference we might just need the scaler and model.

class FraudDetector:
    def __init__(self, model_path='models/fraud_model.pkl', scaler_path='models/scaler.pkl'):
        try:
            self.model = joblib.load(model_path)
            self.scaler = joblib.load(scaler_path)
        except Exception as e:
            raise FileNotFoundError(f"Error loading model or scaler: {e}. Make sure to train the model first.")

    def predict(self, input_data):
        """
        Predict fraud probability for a single transaction or batch.
        
        Args:
            input_data (dict or pd.DataFrame): Transaction data containing columns:
                                               'Time', 'Amount', 'V1'...'V28'
        
        Returns:
            dict: Prediction result containing 'prediction' (0 or 1) and 'probability'.
        """
        if isinstance(input_data, dict):
            df = pd.DataFrame([input_data])
        elif isinstance(input_data, pd.DataFrame):
            df = input_data.copy()
        else:
            raise ValueError("Input must be a dictionary or pandas DataFrame")
            
        # Ensure correct column order and presence
        required_cols = ['Time', 'Amount'] + [f'V{i}' for i in range(1, 29)]
        
        # Check for missing columns
        missing_cols = [col for col in required_cols if col not in df.columns]
        if missing_cols:
             raise ValueError(f"Missing columns: {missing_cols}")

        # Scale Time and Amount
        # Note: In a real prod environment, we should handle the case where input might not have all cols perfectly,
        # but here we assume strict contract.
        
        cols_to_scale = ['Time', 'Amount']
        df[cols_to_scale] = self.scaler.transform(df[cols_to_scale])
        
        # Predict
        prediction = self.model.predict(df)
        probability = self.model.predict_proba(df)[:, 1]
        
        return {
            "prediction": int(prediction[0]),
            "probability": float(probability[0]),
            "is_fraud": bool(prediction[0] == 1)
        }

if __name__ == "__main__":
    # Test inference
    try:
        detector = FraudDetector()
        
        # Create a mock legitimate transaction
        mock_legit = {
            'Time': 100,
            'Amount': 50.0
        }
        for i in range(1, 29):
            mock_legit[f'V{i}'] = np.random.normal(0, 1)
            
        print("Testing with mock legit transaction:")
        result = detector.predict(mock_legit)
        print(result)
        
        # Create a mock fraud transaction (simulate by using high V values if that was the pattern, 
        # or just random for now as we don't know the exact model decision boundary easily without analysis)
        mock_fraud = {
            'Time': 100,
            'Amount': 1000.0
        }
        for i in range(1, 29):
            mock_fraud[f'V{i}'] = np.random.normal(5, 2) # Shifted distribution
            
        print("\nTesting with mock fraud-like transaction:")
        result_fraud = detector.predict(mock_fraud)
        print(result_fraud)
        
    except Exception as e:
        print(f"Inference test failed: {e}")
