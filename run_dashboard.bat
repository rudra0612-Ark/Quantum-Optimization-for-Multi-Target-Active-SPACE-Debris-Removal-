@echo off
REM One-click Windows launcher for the Quantum ADR Streamlit Dashboard
cd /d "%~dp0"

set PY_EXE=C:\Users\rudra\AppData\Local\Python\bin\python.exe
if not exist "%PY_EXE%" (
    set PY_EXE=python
)

echo Starting Quantum ADR Dashboard on http://localhost:8501 ...
start "" "http://localhost:8501"
"%PY_EXE%" -m streamlit run app.py --server.port 8501 --server.address localhost
