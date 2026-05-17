from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import sys
import os
import uvicorn

# Add parent directory to path to import inference module
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from inference.predict import FraudDetector

app = FastAPI(title="Credit Card Fraud Detection API", version="1.0")

# Initialize detector
try:
    detector = FraudDetector()
except Exception as e:
    print(f"Warning: Could not load model. Ensure model is trained first. Error: {e}")
    detector = None

class TransactionInput(BaseModel):
    Time: float
    Amount: float
    V1: float
    V2: float
    V3: float
    V4: float
    V5: float
    V6: float
    V7: float
    V8: float
    V9: float
    V10: float
    V11: float
    V12: float
    V13: float
    V14: float
    V15: float
    V16: float
    V17: float
    V18: float
    V19: float
    V20: float
    V21: float
    V22: float
    V23: float
    V24: float
    V25: float
    V26: float
    V27: float
    V28: float

@app.get("/")
def home():
    return {"message": "Credit Card Fraud Detection API is running"}

@app.post("/predict")
def predict_fraud(transaction: TransactionInput):
    if detector is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    try:
        data = transaction.dict()
        result = detector.predict(data)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
