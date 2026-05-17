@echo off
echo Starting Credit Card Fraud Detection System...

echo.
echo 1. Generating Data...
py data/generate_mock_data.py

echo.
echo 2. Training Model...
py training/train_model.py

echo.
echo 3. Starting API Backend...
start "Fraud Detection API" py -m uvicorn api.app:app --host 0.0.0.0 --port 8000 --reload

echo.
echo 4. Starting Streamlit UI...
timeout /t 5
start "Fraud Detection UI" py -m streamlit run ui/streamlit_app.py

echo.
echo System is running!
echo API: http://localhost:8000
echo UI: http://localhost:8501
pause
