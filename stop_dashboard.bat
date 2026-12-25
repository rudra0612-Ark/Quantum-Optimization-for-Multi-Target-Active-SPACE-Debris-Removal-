@echo off
REM Stop any running Streamlit server on port 8501 (Windows)
for /f "tokens=5" %%a in ('netstat -ano ^| findstr ":8501" ^| findstr "LISTENING"') do (
    echo Stopping PID %%a on port 8501...
    taskkill /PID %%a /F
)
