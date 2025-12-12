@echo off
echo Starting Deepfake Detection System...
echo.
echo Installing dependencies...
pip install -r requirements.txt
echo.
echo Starting Flask application...
echo Open your browser to: http://localhost:5000
echo.
python app.py
pause
