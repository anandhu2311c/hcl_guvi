@echo off
echo Starting AI Interview Coach...
echo.

REM Activate virtual environment
call venv\Scripts\activate.bat

REM Check if activation was successful
if errorlevel 1 (
    echo Error: Could not activate virtual environment
    echo Please run: python -m venv venv
    pause
    exit /b 1
)

echo Virtual environment activated
echo Starting Streamlit app...
echo.

REM Start the Streamlit app
streamlit run app.py

pause
