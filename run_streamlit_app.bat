@echo off
REM Streamlit Application Launcher
REM 台灣股市預測系統 - Streamlit 應用啟動

cd /d "C:\AI_project\ai application"

echo.
echo ========================================
echo   台灣股市預測系統 
echo   Stock Market Prediction System
echo ========================================
echo.
echo Starting Streamlit Application...
echo 請稍候，應用正在啟動...
echo.

REM Check if streamlit is installed
python -m pip show streamlit >nul 2>&1
if errorlevel 1 (
    echo.
    echo ❌ Streamlit not installed
    echo 請先安裝: pip install streamlit
    echo.
    pause
    exit /b 1
)

REM Run streamlit app
echo ✓ Launching application...
echo.
echo 應用網址: http://localhost:8501
echo Press Ctrl+C to stop the server
echo.
pause

python -m streamlit run src\app.py

pause
